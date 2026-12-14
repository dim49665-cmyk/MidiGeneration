"""Датасет «MIDI -> настроение» для Модели 2 (Lakh MIDI Dataset).

Автор: Булат Халилов (khalilbulat)

Разметка настроения — музыкальные эвристики (темп -> arousal,
лад + высота + громкость -> valence, круг Рассела). Токены и метки кэшируются
в .pkl, чтобы не разбирать десятки тысяч MIDI при каждом запуске.
"""
from __future__ import annotations

import os
import pickle
import random
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pretty_midi
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.common import MOOD2IDX, MOODS
from src.tokenizer_midi import MidiTokenizer

warnings.filterwarnings("ignore", category=RuntimeWarning)  # pretty_midi на «кривых» файлах

# Профили Крумхансля—Кесслер
MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def _best_corr(profile: np.ndarray, pc: np.ndarray) -> float:
    if pc.std() == 0:
        return 0.0
    return max(float(np.corrcoef(np.roll(profile, t), pc)[0, 1]) for t in range(12))


def assign_mood_heuristic(pm: pretty_midi.PrettyMIDI) -> str | None:
    notes = [n for i in pm.instruments if not i.is_drum for n in i.notes]
    if len(notes) < 5:
        return None

    _, tempi = pm.get_tempo_changes()
    tempo = float(tempi[0]) if len(tempi) else 120.0
    if not 30 <= tempo <= 250:  # мусорный темп в заголовке — оцениваем по нотам
        try:
            tempo = float(pm.estimate_tempo())
        except Exception:
            tempo = 120.0

    pitches = np.array([n.pitch for n in notes])
    velocities = np.array([n.velocity for n in notes])
    pc = np.bincount(pitches % 12, minlength=12).astype(float)
    pc /= pc.sum()
    is_major = _best_corr(MAJOR_PROFILE, pc) > _best_corr(MINOR_PROFILE, pc)

    arousal = min(1.0, tempo / 200.0)
    valence = 0.5 * is_major + 0.25 * (pitches.mean() - 40) / 80 + 0.25 * (velocities.mean() - 30) / 97
    valence = float(np.clip(valence, 0, 1))

    if valence > 0.55 and arousal > 0.55:
        return "happy"
    if valence > 0.55:
        return "calm"
    if valence <= 0.35 and arousal <= 0.45:
        return "sad"
    if valence <= 0.35 and arousal > 0.65:
        return "angry"
    if valence <= 0.45 and arousal > 0.50:
        return "scary"
    return "neutral"


def process_midi_dir(midi_dir: str, tokenizer: MidiTokenizer, max_files: int, seed: int = 42,
                     min_tokens: int = 20) -> list[dict]:
    files = sorted(Path(midi_dir).rglob("*.mid")) + sorted(Path(midi_dir).rglob("*.midi"))
    print(f"[LMD] найдено MIDI: {len(files)}")
    if not files:
        raise FileNotFoundError(f"В {midi_dir} нет .mid файлов")
    if max_files and len(files) > max_files:
        files = random.Random(seed).sample(files, max_files)
        print(f"[LMD] подвыборка: {max_files}")

    records, skipped = [], 0
    for path in tqdm(files, desc="MIDI -> tokens"):
        try:
            pm = pretty_midi.PrettyMIDI(str(path))
        except Exception:
            skipped += 1
            continue
        mood = assign_mood_heuristic(pm)
        instruments = [i for i in pm.instruments if not i.is_drum and len(i.notes) >= 10]
        if mood is None or not instruments:
            skipped += 1
            continue
        tokens = tokenizer.notes_to_tokens(max(instruments, key=lambda i: len(i.notes)).notes)
        if len(tokens) < min_tokens:
            skipped += 1
            continue
        records.append({"tokens": tokens, "mood": mood, "mood_idx": MOOD2IDX[mood]})

    print(f"[LMD] обработано: {len(records)} | пропущено: {skipped}")
    print("[LMD] настроения:", dict(Counter(r["mood"] for r in records)))
    return records


def make_synthetic_records(tokenizer: MidiTokenizer, per_mood: int = 200, seed: int = 42) -> list[dict]:
    """ТОЛЬКО для проверки, что код запускается. Метрики на этих данных бессмысленны."""
    rng = random.Random(seed)
    records = []
    for mood in MOODS:
        for _ in range(per_mood):
            notes, t = [], 0.0
            for _ in range(rng.randint(20, 80)):
                dur = rng.choice([0.1, 0.2, 0.4, 0.8])
                notes.append(pretty_midi.Note(rng.randint(60, 100), rng.randint(48, 84), t, t + dur))
                t += dur
            records.append({"tokens": tokenizer.notes_to_tokens(notes), "mood": mood,
                            "mood_idx": MOOD2IDX[mood]})
    rng.shuffle(records)
    return records


def load_or_build_records(midi_dir: str, cache_path: str, tokenizer: MidiTokenizer,
                          max_files: int, synthetic: bool = False, seed: int = 42) -> list[dict]:
    if synthetic:
        print("ВНИМАНИЕ: синтетический датасет (только smoke-test)")
        return make_synthetic_records(tokenizer, seed=seed)
    if os.path.exists(cache_path):
        print(f"[LMD] загружаем кэш {cache_path}")
        with open(cache_path, "rb") as f:
            return pickle.load(f)
    records = process_midi_dir(midi_dir, tokenizer, max_files, seed)
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump(records, f)
    return records


class MidiMoodDataset(Dataset):
    """Скользящее окно (шаг seq_len/2): вход = токены [t..t+L), цель = [t+1..t+L+1)."""

    def __init__(self, records: list[dict], seq_len: int, pad_id: int = 0):
        inputs, targets, moods = [], [], []
        for rec in records:
            toks = rec["tokens"]
            for start in range(0, max(len(toks) - 1, 1), max(seq_len // 2, 1)):
                x = toks[start:start + seq_len]
                y = toks[start + 1:start + seq_len + 1]
                if len(y) < 2:
                    continue
                x = x[:len(y)]
                pad = seq_len - len(x)
                inputs.append(x + [pad_id] * pad)
                targets.append(y + [pad_id] * pad)
                moods.append(rec["mood_idx"])
        # int16 хватает для словаря < 32768 и экономит в 4 раза больше RAM, чем int64
        self.inputs = torch.tensor(inputs, dtype=torch.int16)
        self.targets = torch.tensor(targets, dtype=torch.int16)
        self.moods = torch.tensor(moods, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.moods)

    def __getitem__(self, idx: int) -> dict:
        return {"input": self.inputs[idx].long(), "target": self.targets[idx].long(),
                "mood_idx": self.moods[idx]}


def build_lstm_loaders(records: list[dict], seq_len: int, batch_size: int, val_ratio: float = 0.1,
                       seed: int = 42, pad_id: int = 0):
    """Разбиение по ФАЙЛАМ (не по окнам), чтобы куски одной мелодии не попали в обе выборки."""
    records = records[:]
    random.Random(seed).shuffle(records)
    split = int((1 - val_ratio) * len(records))
    train_ds = MidiMoodDataset(records[:split], seq_len, pad_id)
    val_ds = MidiMoodDataset(records[split:], seq_len, pad_id)
    pin = torch.cuda.is_available()
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0,
                              pin_memory=pin, drop_last=len(train_ds) > batch_size)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin)
    print(f"[LSTM] файлов train/val: {split}/{len(records) - split} | окон: {len(train_ds)}/{len(val_ds)}")
    return train_loader, val_loader
