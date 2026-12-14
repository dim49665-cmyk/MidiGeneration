"""Модель 2: MoodConditionedLSTM + генерация мелодии по настроению.

Автор: Булат Халилов (khalilbulat)
"""
from __future__ import annotations

import random

import torch
import torch.nn as nn

from src.common import MOOD2IDX, MOODS
from src.tokenizer_midi import MidiTokenizer

# Музыкальные профили настроений: затравка генерации и темп итогового .mid
MOOD_PROFILES = {
    "happy":   {"tempo_bpm": 130, "pitch_center": 72, "velocity_mean": 90,  "note_duration_ms": 200},
    "sad":     {"tempo_bpm": 60,  "pitch_center": 60, "velocity_mean": 55,  "note_duration_ms": 500},
    "scary":   {"tempo_bpm": 80,  "pitch_center": 48, "velocity_mean": 80,  "note_duration_ms": 150},
    "angry":   {"tempo_bpm": 160, "pitch_center": 64, "velocity_mean": 110, "note_duration_ms": 100},
    "calm":    {"tempo_bpm": 70,  "pitch_center": 65, "velocity_mean": 60,  "note_duration_ms": 600},
    "neutral": {"tempo_bpm": 100, "pitch_center": 60, "velocity_mean": 70,  "note_duration_ms": 300},
}
# Мажорный / минорный / уменьшённый звукоряд для затравки
SEED_SCALES = {
    "happy": [0, 2, 4, 7, 9], "calm": [0, 2, 4, 5, 7], "neutral": [0, 2, 4, 5, 7],
    "sad": [0, 2, 3, 5, 7], "angry": [0, 1, 3, 5, 7], "scary": [0, 1, 3, 6, 9],
}

DEFAULT_LSTM_CFG = {
    "embedding_dim": 256,
    "mood_embed_dim": 32,
    "hidden_dim": 512,
    "num_layers": 3,
    "dropout": 0.3,
}


class MoodConditionedLSTM(nn.Module):
    """
    [token_emb ; mood_emb] -> LSTM (3 слоя) -> LayerNorm -> Linear(vocab).
    Настроение дополнительно инициализирует (h0, c0).
    """

    def __init__(self, vocab_size: int, num_moods: int, cfg: dict | None = None):
        super().__init__()
        cfg = {**DEFAULT_LSTM_CFG, **(cfg or {})}
        self.hidden_dim, self.num_layers = cfg["hidden_dim"], cfg["num_layers"]

        self.token_embed = nn.Embedding(vocab_size, cfg["embedding_dim"], padding_idx=0)
        self.mood_embed = nn.Embedding(num_moods, cfg["mood_embed_dim"])
        self.lstm = nn.LSTM(
            input_size=cfg["embedding_dim"] + cfg["mood_embed_dim"],
            hidden_size=cfg["hidden_dim"], num_layers=cfg["num_layers"],
            dropout=cfg["dropout"] if cfg["num_layers"] > 1 else 0.0, batch_first=True,
        )
        self.mood_to_h0 = nn.Linear(cfg["mood_embed_dim"], cfg["hidden_dim"] * cfg["num_layers"])
        self.mood_to_c0 = nn.Linear(cfg["mood_embed_dim"], cfg["hidden_dim"] * cfg["num_layers"])
        self.output_proj = nn.Sequential(
            nn.LayerNorm(cfg["hidden_dim"]),
            nn.Dropout(cfg["dropout"]),
            nn.Linear(cfg["hidden_dim"], vocab_size),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for name, p in self.named_parameters():
            if "embed" in name:
                continue  # эмбеддинги оставляем со стандартной N(0,1) инициализацией
            if "weight" in name and p.dim() >= 2:
                nn.init.orthogonal_(p)
            elif "bias" in name:
                nn.init.zeros_(p)
        with torch.no_grad():
            self.token_embed.weight[0].zero_()

    def init_hidden(self, mood_idx: torch.Tensor):
        m = self.mood_embed(mood_idx)
        b = mood_idx.size(0)
        h0 = self.mood_to_h0(m).view(b, self.num_layers, self.hidden_dim).permute(1, 0, 2).contiguous()
        c0 = self.mood_to_c0(m).view(b, self.num_layers, self.hidden_dim).permute(1, 0, 2).contiguous()
        return h0, c0

    def forward(self, token_ids: torch.Tensor, mood_idx: torch.Tensor, hidden=None):
        b, t = token_ids.shape
        x = torch.cat([self.token_embed(token_ids),
                       self.mood_embed(mood_idx).unsqueeze(1).expand(b, t, -1)], dim=-1)
        if hidden is None:
            hidden = self.init_hidden(mood_idx)
        out, hidden = self.lstm(x, hidden)
        return self.output_proj(out), hidden


def build_seed(mood: str, tokenizer: MidiTokenizer, n_notes: int = 3, rng: random.Random | None = None):
    """BOS + несколько нот из звукоряда настроения (как в ноутбуке, но в ладу)."""
    rng = rng or random
    prof = MOOD_PROFILES[mood]
    scale = SEED_SCALES[mood]
    seed = [tokenizer.BOS_ID]
    for _ in range(n_notes):
        pitch = prof["pitch_center"] + rng.choice(scale) + rng.choice([-12, 0, 0])
        pitch = max(0, min(127, pitch))
        seed.append(tokenizer.note_on_id(pitch, prof["velocity_mean"]))
        seed.extend(tokenizer.time_shift_ids(prof["note_duration_ms"] / 1000))
        seed.append(tokenizer.note_off_id(pitch))
    return seed


@torch.no_grad()
def generate_melody(model: MoodConditionedLSTM, mood: str, tokenizer: MidiTokenizer,
                    gen_length: int = 256, temperature: float = 0.8, top_k: int = 25,
                    device: torch.device | str = "cpu", seed: int | None = None,
                    min_new_tokens: int | None = None) -> list[int]:
    """Авторегрессивная генерация токенов для заданного настроения.

    min_new_tokens: до этого числа новых токенов <EOS> запрещён (по умолчанию
    gen_length, т.е. мелодия всегда нужной длины). Без этого слабо обученная модель часто сразу выдаёт <EOS>,
    и в .mid остаются только 3 ноты затравки — так было в исходном ноутбуке.
    """
    if mood not in MOOD2IDX:
        raise ValueError(f"Неизвестное настроение {mood!r}. Доступны: {MOODS}")
    rng = random.Random(seed)
    if seed is not None:
        torch.manual_seed(seed)
    model.eval()
    mood_idx = torch.tensor([MOOD2IDX[mood]], device=device)

    generated = build_seed(mood, tokenizer, rng=rng)
    hidden = model.init_hidden(mood_idx)
    # Прогоняем всю затравку, кроме последнего токена: он станет первым входом цикла.
    # (В ноутбуке последний токен затравки подавался в модель дважды.)
    if len(generated) > 1:
        _, hidden = model(torch.tensor([generated[:-1]], device=device), mood_idx, hidden)
    current = torch.tensor([[generated[-1]]], device=device)

    if min_new_tokens is None:
        min_new_tokens = gen_length
    banned = torch.tensor([tokenizer.PAD_ID, tokenizer.BOS_ID], device=device)
    for step in range(gen_length):
        logits, hidden = model(current, mood_idx, hidden)
        logits = logits[0, -1] / max(temperature, 1e-5)
        logits[banned] = -float("inf")
        if step < min_new_tokens:
            logits[tokenizer.EOS_ID] = -float("inf")
        if top_k > 0:
            vals, ids = torch.topk(logits, min(top_k, logits.numel()))
            nxt = ids[torch.multinomial(torch.softmax(vals, -1), 1)]
        else:
            nxt = torch.multinomial(torch.softmax(logits, -1), 1)
        tok = int(nxt.item())
        if tok == tokenizer.EOS_ID:
            break
        generated.append(tok)
        current = nxt.view(1, 1)
    return generated


def load_lstm(checkpoint_path: str, device: torch.device):
    """Загружает модель и токенизатор из чекпойнта train_lstm.py."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    tokenizer = MidiTokenizer.from_state_dict(ckpt["tokenizer"])
    model = MoodConditionedLSTM(tokenizer.VOCAB_SIZE, len(ckpt["moods"]), ckpt["config"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    return model, tokenizer, ckpt


def render_mood_midi(tokenizer: MidiTokenizer, tokens: list[int], mood: str,
                     output_path: str | None = None, apply_tempo: bool = True):
    """Токены -> .mid с темпом настроения.

    Модель генерирует паузы в абсолютном времени, поэтому темп профиля применяем
    как растяжение времени относительно 100 BPM: happy (130) звучит быстрее,
    sad (60) — медленнее. apply_tempo=False — «сырой» выход модели.
    """
    tempo = MOOD_PROFILES[mood]["tempo_bpm"]
    scale = 100.0 / tempo if apply_tempo else 1.0
    return tokenizer.tokens_to_midi(tokens, tempo_bpm=tempo, time_scale=scale, output_path=output_path)
