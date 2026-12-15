"""Сквозной инференс: изображение -> настроение (MoodCNN) -> мелодия (LSTM) -> .mid

Автор: Дмитрий Кузнецов (dim49665-cmyk)

Пример:
    python -m src.pipeline --image examples\\sunset.jpg --out outputs\\sunset.mid
Из кода:
    from src.pipeline import ImageToMidiPipeline
    pipe = ImageToMidiPipeline()
    result = pipe.run("photo.jpg", "photo.mid")
"""
from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, field

import numpy as np
import torch
from PIL import Image

from src.common import MOODS, get_device
from src.dataset_cnn import build_transforms
from src.model_cnn import load_mood_cnn
from src.model_lstm import MOOD_PROFILES, generate_melody, load_lstm, render_mood_midi
from src.tokenizer_midi import midi_stats

DEFAULT_CNN_CKPT = "./outputs/cnn/best_mood_cnn.pth"
DEFAULT_LSTM_CKPT = "./outputs/lstm/best_midi_lstm.pth"


@dataclass
class PipelineResult:
    mood: str
    emotion: str
    mood_probs: dict
    emotion_probs: dict
    embedding: np.ndarray
    midi_path: str
    tempo_bpm: int
    n_tokens: int
    stats: dict = field(default_factory=dict)


class ImageToMidiPipeline:
    def __init__(self, cnn_ckpt: str = DEFAULT_CNN_CKPT, lstm_ckpt: str = DEFAULT_LSTM_CKPT,
                 device: torch.device | None = None):
        for path in (cnn_ckpt, lstm_ckpt):
            if not os.path.exists(path):
                raise FileNotFoundError(f"Нет файла весов {path}. Сначала обучите модели "
                                        f"(src.train_cnn / src.train_lstm) или скачайте артефакты из ClearML.")
        self.device = device or get_device()
        self.cnn, cnn_meta = load_mood_cnn(cnn_ckpt, self.device)
        self.mood_classes = cnn_meta["mood_classes"]
        self.emotion_classes = cnn_meta["emotion_classes"]
        _, self.transform = build_transforms(cnn_meta["config"]["img_size"])
        self.lstm, self.tokenizer, lstm_meta = load_lstm(lstm_ckpt, self.device)
        self.gen_cfg = {k: lstm_meta["config"][k] for k in ("gen_length", "temperature", "top_k")}

    @torch.no_grad()
    def predict_mood(self, image) -> dict:
        """image: путь к файлу или PIL.Image."""
        img = Image.open(image) if isinstance(image, (str, os.PathLike)) else image
        x = self.transform(img.convert("RGB")).unsqueeze(0).to(self.device)
        emo_logits, mood_logits, emb = self.cnn(x)
        mood_p = torch.softmax(mood_logits, 1)[0].cpu().numpy()
        emo_p = torch.softmax(emo_logits, 1)[0].cpu().numpy()
        mood = self.mood_classes[int(mood_p.argmax())]
        return {
            "mood": mood if mood in MOODS else "neutral",
            "emotion": self.emotion_classes[int(emo_p.argmax())],
            "mood_probs": {c: float(p) for c, p in zip(self.mood_classes, mood_p)},
            "emotion_probs": {c: float(p) for c, p in zip(self.emotion_classes, emo_p)},
            "embedding": emb[0].cpu().numpy(),
        }

    def run(self, image, output_midi_path: str = "output.mid", mood_override: str | None = None,
            gen_length: int | None = None, temperature: float | None = None, top_k: int | None = None,
            seed: int | None = None) -> PipelineResult:
        pred = self.predict_mood(image)
        mood = mood_override or pred["mood"]
        tokens = generate_melody(
            self.lstm, mood, self.tokenizer,
            gen_length=gen_length or self.gen_cfg["gen_length"],
            temperature=temperature if temperature is not None else self.gen_cfg["temperature"],
            top_k=top_k if top_k is not None else self.gen_cfg["top_k"],
            device=self.device, seed=seed,
        )
        os.makedirs(os.path.dirname(os.path.abspath(output_midi_path)), exist_ok=True)
        pm = render_mood_midi(self.tokenizer, tokens, mood, output_midi_path)
        return PipelineResult(
            mood=mood, emotion=pred["emotion"], mood_probs=pred["mood_probs"],
            emotion_probs=pred["emotion_probs"], embedding=pred["embedding"],
            midi_path=output_midi_path, tempo_bpm=MOOD_PROFILES[mood]["tempo_bpm"],
            n_tokens=len(tokens), stats=midi_stats(pm),
        )


def main():
    p = argparse.ArgumentParser(description="Image -> mood -> MIDI")
    p.add_argument("--image", required=True)
    p.add_argument("--out", default="outputs/result.mid")
    p.add_argument("--cnn-ckpt", default=DEFAULT_CNN_CKPT)
    p.add_argument("--lstm-ckpt", default=DEFAULT_LSTM_CKPT)
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--length", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    a = p.parse_args()

    pipe = ImageToMidiPipeline(a.cnn_ckpt, a.lstm_ckpt)
    r = pipe.run(a.image, a.out, gen_length=a.length, temperature=a.temperature, top_k=a.top_k, seed=a.seed)
    print(f"Изображение: {a.image}")
    print(f"Настроение:  {r.mood}   (эмоция ArtEmis: {r.emotion})")
    for m, prob in sorted(r.mood_probs.items(), key=lambda kv: -kv[1]):
        print(f"  {m:8s} {prob:.3f} {'█' * int(prob * 30)}")
    print(f"MIDI: {r.midi_path} | темп {r.tempo_bpm} BPM | токенов {r.n_tokens} | {r.stats}")


if __name__ == "__main__":
    main()
