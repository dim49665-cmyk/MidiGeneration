"""Событийный MIDI-токенизатор (NOTE_ON / NOTE_OFF / TIME_SHIFT) + анализ MIDI.

Автор: Булат Халилов (khalilbulat)

Словарь (4327 токенов при настройках по умолчанию):
    <PAD>=0, <BOS>=1, <EOS>=2
    NOTE_ON_{pitch}_{vel_bin}  128 × 32
    NOTE_OFF_{pitch}           128
    TIME_SHIFT_{i}             100, сдвиг = (i + 1) × 20 мс  (20 … 2000 мс)

Отличия от ноутбука:
  * кодирование идёт по общему списку событий (начала и концы нот), поэтому
    время не «уплывает»: в ноутбуке сдвиг между нотами считался от начала
    прошлой ноты, а при декодировании курсор уже был сдвинут на её длительность;
  * один и тот же шаг квантования при кодировании и декодировании;
  * паузы длиннее 2 с кодируются несколькими TIME_SHIFT, а не обрезаются.
"""
from __future__ import annotations

from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pretty_midi

DEFAULT_TOKENIZER_CFG = {
    "max_pitch": 128,
    "velocity_bins": 32,
    "time_shift_bins": 100,
    "max_time_shift_ms": 2000,
}

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


class MidiTokenizer:
    def __init__(self, cfg: dict | None = None):
        self.cfg = {**DEFAULT_TOKENIZER_CFG, **(cfg or {})}
        self.step_ms = self.cfg["max_time_shift_ms"] / self.cfg["time_shift_bins"]
        self._build_vocab()

    # ------------------------------------------------------------------ vocab
    def _build_vocab(self) -> None:
        tokens = ["<PAD>", "<BOS>", "<EOS>"]
        tokens += [f"NOTE_ON_{p}_{v}" for p in range(self.cfg["max_pitch"])
                   for v in range(self.cfg["velocity_bins"])]
        tokens += [f"NOTE_OFF_{p}" for p in range(self.cfg["max_pitch"])]
        tokens += [f"TIME_SHIFT_{i}" for i in range(self.cfg["time_shift_bins"])]
        self.vocab = {t: i for i, t in enumerate(tokens)}
        self.idx2token = {i: t for t, i in self.vocab.items()}
        self.PAD_ID, self.BOS_ID, self.EOS_ID = 0, 1, 2
        self.VOCAB_SIZE = len(tokens)

    def state_dict(self) -> dict:
        """Вместо pickle всего объекта сохраняем только конфиг (надёжнее между версиями)."""
        return {"cfg": self.cfg}

    @classmethod
    def from_state_dict(cls, state: dict) -> "MidiTokenizer":
        return cls(state["cfg"])

    # ------------------------------------------------------------- helpers
    def note_on_id(self, pitch: int, velocity: int) -> int:
        vel_bin = min(int(velocity / 128 * self.cfg["velocity_bins"]), self.cfg["velocity_bins"] - 1)
        return self.vocab[f"NOTE_ON_{int(pitch)}_{vel_bin}"]

    def note_off_id(self, pitch: int) -> int:
        return self.vocab[f"NOTE_OFF_{int(pitch)}"]

    def time_shift_ids(self, seconds: float) -> list[int]:
        """Пауза в секундах -> один или несколько токенов TIME_SHIFT."""
        n_steps = int(round(seconds * 1000 / self.step_ms))
        ids = []
        max_bins = self.cfg["time_shift_bins"]
        while n_steps > 0:
            k = min(n_steps, max_bins)
            ids.append(self.vocab[f"TIME_SHIFT_{k - 1}"])
            n_steps -= k
        return ids

    # -------------------------------------------------------------- encode
    def midi_to_tokens(self, midi_path: str, min_notes: int = 10) -> list[int] | None:
        """MIDI -> токены. Берём не-ударный инструмент с наибольшим числом нот."""
        try:
            pm = pretty_midi.PrettyMIDI(str(midi_path))
        except Exception:
            return None
        instruments = [i for i in pm.instruments if not i.is_drum and len(i.notes) >= min_notes]
        if not instruments:
            return None
        instrument = max(instruments, key=lambda i: len(i.notes))
        return self.notes_to_tokens(instrument.notes)

    def notes_to_tokens(self, notes) -> list[int]:
        events = []  # (time, order, kind, pitch, velocity); NOTE_OFF раньше NOTE_ON в один момент
        for n in notes:
            if not 0 <= n.pitch < self.cfg["max_pitch"] or n.end <= n.start:
                continue
            events.append((n.start, 1, "on", n.pitch, n.velocity))
            events.append((n.end, 0, "off", n.pitch, 0))
        events.sort(key=lambda e: (e[0], e[1]))

        tokens = [self.BOS_ID]
        cursor = 0.0  # время уже закодированное токенами (с учётом квантования)
        for t, _, kind, pitch, vel in events:
            shift_ids = self.time_shift_ids(t - cursor)
            tokens.extend(shift_ids)
            cursor += sum((int(self.idx2token[i].rsplit("_", 1)[1]) + 1) for i in shift_ids) * self.step_ms / 1000
            tokens.append(self.note_on_id(pitch, vel) if kind == "on" else self.note_off_id(pitch))
        tokens.append(self.EOS_ID)
        return tokens

    # -------------------------------------------------------------- decode
    def tokens_to_midi(self, tokens, tempo_bpm: float = 120.0, time_scale: float = 1.0,
                       program: int = 0, output_path: str | None = None) -> pretty_midi.PrettyMIDI:
        """Токены -> PrettyMIDI. time_scale < 1 ускоряет мелодию, > 1 замедляет."""
        pm = pretty_midi.PrettyMIDI(initial_tempo=float(tempo_bpm))
        inst = pretty_midi.Instrument(program=program)
        now, active = 0.0, {}

        for tok_id in tokens:
            tok = self.idx2token.get(int(tok_id), "<PAD>")
            if tok.startswith("<"):
                continue
            if tok.startswith("TIME_SHIFT_"):
                now += (int(tok.rsplit("_", 1)[1]) + 1) * self.step_ms / 1000 * time_scale
            elif tok.startswith("NOTE_ON_"):
                _, _, pitch, vel_bin = tok.split("_")
                pitch = int(pitch)
                velocity = int((int(vel_bin) + 0.5) / self.cfg["velocity_bins"] * 127)
                if pitch in active:  # повторное включение — закрываем предыдущую ноту
                    s, v = active.pop(pitch)
                    inst.notes.append(pretty_midi.Note(v, pitch, s, max(now, s + 0.05)))
                active[pitch] = (now, velocity)
            elif tok.startswith("NOTE_OFF_"):
                pitch = int(tok.rsplit("_", 1)[1])
                if pitch in active:
                    s, v = active.pop(pitch)
                    inst.notes.append(pretty_midi.Note(v, pitch, s, max(now, s + 0.05)))

        for pitch, (s, v) in active.items():  # незакрытые ноты
            inst.notes.append(pretty_midi.Note(v, pitch, s, max(now, s) + 0.25))
        inst.notes.sort(key=lambda n: n.start)
        pm.instruments.append(inst)
        if output_path:
            pm.write(str(output_path))
        return pm


# ---------------------------------------------------------------- анализ MIDI
def midi_stats(pm: pretty_midi.PrettyMIDI) -> dict:
    notes = [n for i in pm.instruments for n in i.notes]
    if not notes:
        return {"notes": 0}
    pitches = [n.pitch for n in notes]
    return {
        "notes": len(notes),
        "duration_sec": round(pm.get_end_time(), 2),
        "pitch_min": min(pitches),
        "pitch_max": max(pitches),
        "pitch_mean": round(float(np.mean(pitches)), 1),
        "velocity_mean": round(float(np.mean([n.velocity for n in notes])), 1),
        "note_ms_mean": round(float(np.mean([n.end - n.start for n in notes])) * 1000),
    }


def plot_midi_analysis(pm: pretty_midi.PrettyMIDI, title: str = "") -> plt.Figure:
    """Piano roll + хроматический профиль + распределение длительностей."""
    notes = [n for i in pm.instruments for n in i.notes]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle(title or "Анализ мелодии", fontsize=13)
    if not notes:
        for ax in axes:
            ax.text(0.5, 0.5, "нет нот", ha="center", va="center")
            ax.axis("off")
        return fig

    # Piano roll: горизонтальные отрезки нота-длительность
    for n in notes:
        axes[0].plot([n.start, n.end], [n.pitch, n.pitch], lw=4, solid_capstyle="butt",
                     color=plt.cm.YlOrRd(0.3 + 0.7 * n.velocity / 127))
    axes[0].set_xlabel("Время (с)")
    axes[0].set_ylabel("Питч (MIDI)")
    axes[0].set_title("Piano Roll")
    axes[0].grid(alpha=0.3)

    pc = Counter(n.pitch % 12 for n in notes)
    axes[1].bar(range(12), [pc.get(i, 0) for i in range(12)], color="steelblue")
    axes[1].set_xticks(range(12))
    axes[1].set_xticklabels(NOTE_NAMES)
    axes[1].set_title("Хроматический профиль")
    axes[1].set_ylabel("Частота")

    dur_ms = [(n.end - n.start) * 1000 for n in notes]
    n_bins = int(min(20, max(1, len(set(np.round(dur_ms, 1))))))  # безопасный расчёт bins
    axes[2].hist(dur_ms, bins=n_bins, color="salmon", edgecolor="black")
    axes[2].set_xlabel("Длительность (мс)")
    axes[2].set_ylabel("Количество нот")
    axes[2].set_title("Распределение длительностей")
    fig.tight_layout()
    return fig
