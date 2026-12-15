"""Обучение Модели 2 (MoodConditionedLSTM) на Lakh MIDI Dataset с трекингом в ClearML.

Автор: Булат Халилов (khalilbulat)

Запуск (из корня репозитория):
    python -m src.train_lstm --midi-dir data\\lmd_full --max-files 10000
Smoke-test без датасета и ClearML (метрики бессмысленны!):
    python -m src.train_lstm --synthetic --epochs 2 --clearml off
"""
from __future__ import annotations

import argparse
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from src.common import MOODS, get_device, init_clearml, set_seed
from src.dataset_lstm import build_lstm_loaders, load_or_build_records
from src.model_lstm import MoodConditionedLSTM, generate_melody, render_mood_midi
from src.tokenizer_midi import MidiTokenizer, midi_stats, plot_midi_analysis

CONFIG = {
    "midi_dir": "./data/lmd_full/",
    "output_dir": "./outputs/lstm/",
    "cache_path": "./outputs/lstm/dataset_cache.pkl",
    "max_files": 10000,
    # токенизатор
    "max_pitch": 128, "velocity_bins": 32, "time_shift_bins": 100, "max_time_shift_ms": 2000,
    # модель
    "embedding_dim": 256, "mood_embed_dim": 32, "hidden_dim": 512, "num_layers": 3, "dropout": 0.3,
    # обучение
    "max_seq_len": 512, "batch_size": 64, "num_epochs": 24, "learning_rate": 1e-3,
    "weight_decay": 1e-2, "grad_clip": 1.0, "val_ratio": 0.1, "seed": 42, "use_amp": True,
    # генерация
    "gen_length": 256, "temperature": 0.8, "top_k": 25,
}


def parse_args():
    p = argparse.ArgumentParser(description="Train MoodConditionedLSTM (Lakh MIDI)")
    p.add_argument("--midi-dir", default=CONFIG["midi_dir"])
    p.add_argument("--output-dir", default=CONFIG["output_dir"])
    p.add_argument("--max-files", type=int, default=CONFIG["max_files"])
    p.add_argument("--epochs", type=int, default=CONFIG["num_epochs"])
    p.add_argument("--batch-size", type=int, default=CONFIG["batch_size"])
    p.add_argument("--synthetic", action="store_true", help="синтетические данные (только проверка кода)")
    p.add_argument("--clearml", choices=["on", "offline", "off"], default="on")
    return p.parse_args()


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None, cfg=None):
    training = optimizer is not None
    model.train(training)
    total_loss, total_tokens, correct = 0.0, 0, 0
    amp = cfg["use_amp"] and device.type == "cuda"

    with torch.set_grad_enabled(training):
        for batch in tqdm(loader, desc="train" if training else "val", leave=False):
            x = batch["input"].to(device, non_blocking=True)
            y = batch["target"].to(device, non_blocking=True)
            m = batch["mood_idx"].to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits, _ = model(x, m)
                loss = criterion(logits.reshape(-1, logits.size(-1)).float(), y.reshape(-1))
            if training:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
                scaler.step(optimizer)
                scaler.update()
            mask = y != 0
            n_tok = int(mask.sum().item())
            total_loss += loss.item() * n_tok  # усредняем по токенам, а не по батчам
            total_tokens += n_tok
            correct += int(((logits.argmax(-1) == y) & mask).sum().item())

    avg = total_loss / max(total_tokens, 1)
    return {"loss": avg, "perplexity": math.exp(min(avg, 20)), "token_acc": correct / max(total_tokens, 1)}


def plot_curves(history):
    ep = range(1, len(history["train"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, key, title in zip(axes, ["loss", "perplexity"], ["Loss (Cross-Entropy)", "Perplexity"]):
        ax.plot(ep, [m[key] for m in history["train"]], marker="o", label="Train")
        ax.plot(ep, [m[key] for m in history["val"]], marker="o", label="Val")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    return fig


def main():
    args = parse_args()
    cfg = dict(CONFIG)
    cfg.update({"midi_dir": args.midi_dir, "output_dir": args.output_dir, "max_files": args.max_files,
                "num_epochs": args.epochs, "batch_size": args.batch_size,
                "cache_path": os.path.join(args.output_dir, "dataset_cache.pkl"),
                "synthetic": args.synthetic})

    task, logger = init_clearml("LSTM-MIDI-Generator", cfg, args.clearml)
    if task and args.synthetic:
        task.add_tags(["synthetic-smoke-test"])
    set_seed(cfg["seed"])
    device = get_device()
    os.makedirs(cfg["output_dir"], exist_ok=True)
    print(f"Устройство: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    tokenizer = MidiTokenizer({k: cfg[k] for k in ("max_pitch", "velocity_bins", "time_shift_bins", "max_time_shift_ms")})
    records = load_or_build_records(cfg["midi_dir"], cfg["cache_path"], tokenizer, cfg["max_files"],
                                    synthetic=args.synthetic, seed=cfg["seed"])
    train_loader, val_loader = build_lstm_loaders(records, cfg["max_seq_len"], cfg["batch_size"],
                                                  cfg["val_ratio"], cfg["seed"], tokenizer.PAD_ID)
    if logger:
        counts = [sum(r["mood"] == m for r in records) for m in MOODS]
        logger.report_histogram("Dataset", "mood distribution", iteration=0, values=counts, xlabels=MOODS)
        logger.report_single_value("dataset_files", len(records))

    model = MoodConditionedLSTM(tokenizer.VOCAB_SIZE, len(MOODS), cfg).to(device)
    print(f"Параметров: {sum(p.numel() for p in model.parameters()):,} | словарь: {tokenizer.VOCAB_SIZE}")
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.PAD_ID)
    optimizer = optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["num_epochs"], eta_min=1e-6)
    scaler = torch.amp.GradScaler(device.type, enabled=cfg["use_amp"] and device.type == "cuda")

    history = {"train": [], "val": []}
    best_loss, best_path = float("inf"), os.path.join(cfg["output_dir"], "best_midi_lstm.pth")
    for epoch in range(1, cfg["num_epochs"] + 1):
        tr = run_epoch(model, train_loader, criterion, device, optimizer, scaler, cfg)
        va = run_epoch(model, val_loader, criterion, device, cfg=cfg)
        scheduler.step()
        history["train"].append(tr)
        history["val"].append(va)

        if logger:
            for split, met in (("train", tr), ("val", va)):
                logger.report_scalar("Loss", split, met["loss"], epoch)
                logger.report_scalar("Perplexity", split, met["perplexity"], epoch)
                logger.report_scalar("Token Accuracy", split, met["token_acc"], epoch)
            logger.report_scalar("Learning Rate", "lr", optimizer.param_groups[0]["lr"], epoch)

        if va["loss"] < best_loss:
            best_loss = va["loss"]
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(), "val_loss": best_loss,
                        "config": cfg, "moods": MOODS, "tokenizer": tokenizer.state_dict()}, best_path)
            print(f"  ✓ лучшая модель (val loss = {best_loss:.4f})")
        print(f"Epoch [{epoch:02d}/{cfg['num_epochs']}] train loss {tr['loss']:.4f} PPL {tr['perplexity']:.1f} || "
              f"val loss {va['loss']:.4f} PPL {va['perplexity']:.1f} acc {va['token_acc']:.3f}")

    fig = plot_curves(history)
    fig.savefig(os.path.join(cfg["output_dir"], "lstm_training_curves.png"), dpi=150)
    if logger:
        logger.report_matplotlib_figure("Training curves", "LSTM", fig, iteration=cfg["num_epochs"],
                                        report_interactive=True)
    plt.close(fig)
    with open(os.path.join(cfg["output_dir"], "history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    # ---------- генерация примеров для всех настроений ----------
    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    samples_dir = os.path.join(cfg["output_dir"], "samples")
    os.makedirs(samples_dir, exist_ok=True)
    all_stats = {}
    for mood in MOODS:
        tokens = generate_melody(model, mood, tokenizer, cfg["gen_length"], cfg["temperature"],
                                 cfg["top_k"], device, seed=cfg["seed"])
        path = os.path.join(samples_dir, f"melody_{mood}.mid")
        pm = render_mood_midi(tokenizer, tokens, mood, path)
        all_stats[mood] = {"tokens": len(tokens), **midi_stats(pm)}
        print(f"  {mood:8s}: {all_stats[mood]}")
        fig = plot_midi_analysis(pm, f"Сгенерированная мелодия: {mood}")
        fig.savefig(os.path.join(samples_dir, f"melody_{mood}_analysis.png"), dpi=120)
        if logger:
            # Piano roll и хроматический профиль — интерактивный график во вкладке PLOTS
            logger.report_matplotlib_figure("Generated MIDI analysis", mood, fig,
                                            iteration=cfg["num_epochs"], report_interactive=True)
            task.upload_artifact(f"melody_{mood}.mid", artifact_object=path)
        plt.close(fig)

    with open(os.path.join(samples_dir, "samples_stats.json"), "w", encoding="utf-8") as f:
        json.dump(all_stats, f, indent=2, ensure_ascii=False)

    if logger:
        import pandas as pd
        stats_df = pd.DataFrame(all_stats).T.reset_index().rename(columns={"index": "mood"})
        logger.report_table("Generated samples", "stats", iteration=cfg["num_epochs"], table_plot=stats_df)
        logger.report_single_value("best_val_loss", best_loss)
        logger.report_single_value("best_val_perplexity", math.exp(min(best_loss, 20)))
        logger.report_single_value("best_epoch", ckpt["epoch"])
        task.upload_artifact("best_midi_lstm", artifact_object=best_path)
        task.flush(wait_for_uploads=True)
        task.close()

    print(f"\nГотово. Лучший val loss {best_loss:.4f} (PPL {math.exp(min(best_loss, 20)):.1f}). Веса: {best_path}")


if __name__ == "__main__":
    main()
