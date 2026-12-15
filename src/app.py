"""Веб-интерфейс Gradio: картинка -> настроение -> MIDI.

Автор: Булат Халилов (khalilbulat)

Запуск:  python -m src.app            (откроется http://127.0.0.1:7860)
"""
from __future__ import annotations

import argparse
import os
import tempfile
import time

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pretty_midi

from src.common import MOODS
from src.pipeline import DEFAULT_CNN_CKPT, DEFAULT_LSTM_CKPT, ImageToMidiPipeline
from src.tokenizer_midi import plot_midi_analysis

MOOD_RU = {"happy": "радость", "calm": "спокойствие", "sad": "грусть",
           "angry": "злость", "scary": "страх", "neutral": "нейтральное"}

PIPE: ImageToMidiPipeline | None = None


def generate(image, mood_choice, temperature, top_k, length, seed):
    if image is None:
        raise gr.Error("Загрузите изображение")
    out_dir = os.path.join(tempfile.gettempdir(), "midigeneration")
    os.makedirs(out_dir, exist_ok=True)
    override = None if mood_choice == "авто (по картинке)" else mood_choice
    midi_path = os.path.join(out_dir, f"melody_{int(time.time() * 1000)}.mid")

    r = PIPE.run(image, midi_path, mood_override=override, gen_length=int(length),
                 temperature=float(temperature), top_k=int(top_k),
                 seed=int(seed) if seed is not None and seed >= 0 else None)

    fig = plot_midi_analysis(pretty_midi.PrettyMIDI(midi_path), f"Мелодия: {r.mood}")
    summary = (
        f"### Настроение: **{r.mood}** ({MOOD_RU.get(r.mood, '')})\n"
        f"Эмоция ArtEmis: **{r.emotion}**"
        + (" · *настроение задано вручную*" if override else "") + "\n\n"
        f"Темп: {r.tempo_bpm} BPM · нот: {r.stats.get('notes', 0)} · "
        f"длительность: {r.stats.get('duration_sec', 0)} с · токенов: {r.n_tokens}"
    )
    mood_label = {f"{m} ({MOOD_RU[m]})": p for m, p in r.mood_probs.items()}
    plt.close(fig)
    return summary, mood_label, r.emotion_probs, fig, midi_path


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="MidiGeneration — музыка по настроению картинки") as demo:
        gr.Markdown(
            "# 🎨 → 🎵 Генерация MIDI-мелодии по настроению изображения\n"
            "**Модель 1** (ResNet50, ArtEmis) определяет настроение картинки, "
            "**Модель 2** (LSTM, Lakh MIDI) сочиняет мелодию в этом настроении."
        )
        with gr.Row():
            with gr.Column(scale=1):
                image = gr.Image(type="pil", label="Изображение")
                mood_choice = gr.Dropdown(["авто (по картинке)"] + MOODS, value="авто (по картинке)",
                                          label="Настроение")
                with gr.Accordion("Параметры генерации", open=False):
                    temperature = gr.Slider(0.3, 1.5, value=0.8, step=0.05, label="Temperature")
                    top_k = gr.Slider(1, 100, value=25, step=1, label="Top-k")
                    length = gr.Slider(64, 1024, value=256, step=32, label="Длина (токенов)")
                    seed = gr.Number(value=-1, precision=0, label="Seed (-1 = случайно)")
                btn = gr.Button("Сгенерировать мелодию", variant="primary")
            with gr.Column(scale=1):
                summary = gr.Markdown()
                mood_probs = gr.Label(num_top_classes=6, label="Вероятности настроений")
                emotion_probs = gr.Label(num_top_classes=4, label="Топ эмоций ArtEmis")
                midi_file = gr.File(label="Скачать .mid")
        plot = gr.Plot(label="Piano roll и хроматический профиль")
        btn.click(generate, [image, mood_choice, temperature, top_k, length, seed],
                  [summary, mood_probs, emotion_probs, plot, midi_file])
    return demo


def main():
    global PIPE
    p = argparse.ArgumentParser()
    p.add_argument("--cnn-ckpt", default=DEFAULT_CNN_CKPT)
    p.add_argument("--lstm-ckpt", default=DEFAULT_LSTM_CKPT)
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true", help="публичная ссылка *.gradio.live на 72 ч")
    a = p.parse_args()
    PIPE = ImageToMidiPipeline(a.cnn_ckpt, a.lstm_ckpt)
    print(f"Модели загружены на {PIPE.device}")
    build_ui().launch(server_name="127.0.0.1", server_port=a.port, share=a.share)


if __name__ == "__main__":
    main()
