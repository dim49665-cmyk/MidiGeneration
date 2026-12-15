"""Обучение Модели 1 (MoodCNN) на ArtEmis v2.0 + WikiArt с трекингом в ClearML.

Автор: Дмитрий Кузнецов (dim49665-cmyk)

Запуск (из корня репозитория, Windows / PowerShell):
    python -m src.train_cnn --artemis-csv data\\artemis_dataset_release_v2.csv --images-dir data\\wikiart
Быстрая проверка без интернета и ClearML:
    python -m src.train_cnn ... --epochs 2 --max-images 200 --clearml off
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from tqdm import tqdm

from src.common import EMOTIONS, MOODS, get_device, init_clearml, set_seed
from src.dataset_cnn import build_loaders, load_artemis, split_dataframe
from src.model_cnn import MoodCNN

CONFIG = {
    "artemis_csv": "./data/artemis_dataset_release_v2.csv",
    "images_dir": "./data/wikiart/",
    "output_dir": "./outputs/cnn/",
    "max_images": 0,          # 0 = все найденные изображения
    "img_size": 224,
    "batch_size": 32,
    "num_epochs": 17,
    "unfreeze_epoch": 5,      # с этой эпохи размораживаем backbone
    "learning_rate": 1e-4,
    "backbone_lr_mult": 0.1,
    "weight_decay": 1e-4,
    "dropout": 0.5,
    "embedding_dim": 64,
    "alpha_mood": 0.6,        # вес лосса настроения; (1 - alpha) — эмоций
    "val_split": 0.15,
    "test_split": 0.10,
    "seed": 42,
    "pretrained": True,
    "use_amp": True,          # смешанная точность на GPU (RTX 5060 Ti)
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train MoodCNN (ArtEmis)")
    p.add_argument("--artemis-csv", default=CONFIG["artemis_csv"])
    p.add_argument("--images-dir", default=CONFIG["images_dir"])
    p.add_argument("--output-dir", default=CONFIG["output_dir"])
    p.add_argument("--epochs", type=int, default=CONFIG["num_epochs"])
    p.add_argument("--batch-size", type=int, default=CONFIG["batch_size"])
    p.add_argument("--max-images", type=int, default=CONFIG["max_images"])
    p.add_argument("--no-pretrained", action="store_true", help="без весов ImageNet (только для тестов)")
    p.add_argument("--clearml", choices=["on", "offline", "off"], default="on")
    return p.parse_args()


def class_weights(labels: np.ndarray, num_classes: int, device) -> torch.Tensor:
    counts = np.bincount(labels, minlength=num_classes).astype(float)
    counts[counts == 0] = 1.0  # класс отсутствует — вес не важен
    w = len(labels) / (num_classes * counts)
    return torch.tensor(w, dtype=torch.float32, device=device)


def run_epoch(model, loader, crit_e, crit_m, alpha, device, optimizer=None, scaler=None, use_amp=False):
    """Одна эпоха обучения (optimizer задан) или валидации (optimizer=None)."""
    training = optimizer is not None
    model.train(training)
    total_loss, n_batches = 0.0, 0
    correct_e = correct_m = total = 0
    amp = use_amp and device.type == "cuda"

    with torch.set_grad_enabled(training):
        for images, emo, mood in tqdm(loader, desc="train" if training else "val", leave=False):
            images, emo, mood = images.to(device), emo.to(device), mood.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                emo_logits, mood_logits, _ = model(images)
                loss = alpha * crit_m(mood_logits, mood) + (1 - alpha) * crit_e(emo_logits, emo)
            if training:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            total_loss += loss.item()
            n_batches += 1
            correct_e += (emo_logits.argmax(1) == emo).sum().item()
            correct_m += (mood_logits.argmax(1) == mood).sum().item()
            total += images.size(0)

    return {
        "loss": total_loss / max(n_batches, 1),
        "acc_emotion": correct_e / max(total, 1),
        "acc_mood": correct_m / max(total, 1),
    }


def make_optimizer(model, cfg, phase: int):
    if phase == 1:  # только neck + головы
        params = [p for p in model.parameters() if p.requires_grad]
        return optim.AdamW(params, lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    head_params = (list(model.neck.parameters()) + list(model.emotion_head.parameters())
                   + list(model.mood_head.parameters()))
    return optim.AdamW([
        {"params": model.feature_extractor.parameters(),
         "lr": cfg["learning_rate"] * cfg["backbone_lr_mult"]},
        {"params": head_params},
    ], lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])


def plot_curves(history: dict):
    ep = range(1, len(history["train"]) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, key, title in zip(axes, ["loss", "acc_mood", "acc_emotion"],
                              ["Loss", "Mood Accuracy", "Emotion Accuracy (9 классов)"]):
        ax.plot(ep, [m[key] for m in history["train"]], marker="o", label="Train")
        ax.plot(ep, [m[key] for m in history["val"]], marker="o", label="Val")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    return fig


def evaluate_test(model, loader, device):
    model.eval()
    y_mood, p_mood, y_emo, p_emo = [], [], [], []
    with torch.no_grad():
        for images, emo, mood in loader:
            emo_logits, mood_logits, _ = model(images.to(device))
            p_mood += mood_logits.argmax(1).cpu().tolist()
            p_emo += emo_logits.argmax(1).cpu().tolist()
            y_mood += mood.tolist()
            y_emo += emo.tolist()
    return np.array(y_mood), np.array(p_mood), np.array(y_emo), np.array(p_emo)


def main():
    args = parse_args()
    cfg = dict(CONFIG)
    cfg.update({
        "artemis_csv": args.artemis_csv, "images_dir": args.images_dir,
        "output_dir": args.output_dir, "num_epochs": args.epochs,
        "batch_size": args.batch_size, "max_images": args.max_images,
        "pretrained": not args.no_pretrained,
    })

    task, logger = init_clearml("CNN-Mood-Classifier", cfg, args.clearml)
    set_seed(cfg["seed"])
    device = get_device()
    os.makedirs(cfg["output_dir"], exist_ok=True)
    print(f"Устройство: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    # ---------------- данные ----------------
    df = load_artemis(cfg["artemis_csv"], cfg["images_dir"], cfg["max_images"] or None, cfg["seed"])
    train_df, val_df, test_df = split_dataframe(df, cfg["val_split"], cfg["test_split"], cfg["seed"])
    print(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")
    print("Распределение настроений (train):", train_df["mood"].value_counts().to_dict())
    train_loader, val_loader, test_loader = build_loaders(
        train_df, val_df, test_df, cfg["img_size"], cfg["batch_size"])

    if logger:
        dist = df["mood"].value_counts().reindex(MOODS, fill_value=0)
        logger.report_histogram("Dataset", "mood distribution", iteration=0,
                                values=dist.values.tolist(), xlabels=MOODS)
        logger.report_single_value("dataset_size", len(df))

    # ---------------- модель ----------------
    model = MoodCNN(len(EMOTIONS), len(MOODS), cfg["embedding_dim"], cfg["dropout"],
                    pretrained=cfg["pretrained"]).to(device)
    model.freeze_backbone()

    crit_e = nn.CrossEntropyLoss(weight=class_weights(train_df["emotion_idx"].values, len(EMOTIONS), device))
    crit_m = nn.CrossEntropyLoss(weight=class_weights(train_df["mood_idx"].values, len(MOODS), device))
    optimizer = make_optimizer(model, cfg, phase=1)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(cfg["unfreeze_epoch"] - 1, 1), eta_min=1e-6)
    scaler = torch.amp.GradScaler(device.type, enabled=cfg["use_amp"] and device.type == "cuda")

    history = {"train": [], "val": []}
    best_acc, best_path = -1.0, os.path.join(cfg["output_dir"], "best_mood_cnn.pth")

    for epoch in range(1, cfg["num_epochs"] + 1):
        if epoch == cfg["unfreeze_epoch"]:
            print(f"[epoch {epoch}] размораживаем backbone (fine-tuning)")
            model.unfreeze_backbone()
            optimizer = make_optimizer(model, cfg, phase=2)
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(cfg["num_epochs"] - cfg["unfreeze_epoch"] + 1, 1), eta_min=1e-6)

        tr = run_epoch(model, train_loader, crit_e, crit_m, cfg["alpha_mood"], device,
                       optimizer, scaler, cfg["use_amp"])
        va = run_epoch(model, val_loader, crit_e, crit_m, cfg["alpha_mood"], device, use_amp=cfg["use_amp"])
        scheduler.step()
        history["train"].append(tr)
        history["val"].append(va)

        if logger:
            logger.report_scalar("Loss", "train", tr["loss"], epoch)
            logger.report_scalar("Loss", "val", va["loss"], epoch)
            logger.report_scalar("Mood Accuracy", "train", tr["acc_mood"], epoch)
            logger.report_scalar("Mood Accuracy", "val", va["acc_mood"], epoch)
            logger.report_scalar("Emotion Accuracy", "train", tr["acc_emotion"], epoch)
            logger.report_scalar("Emotion Accuracy", "val", va["acc_emotion"], epoch)
            logger.report_scalar("Learning Rate", "head", optimizer.param_groups[-1]["lr"], epoch)

        if va["acc_mood"] > best_acc:
            best_acc = va["acc_mood"]
            torch.save({  # без состояния оптимизатора: файл ~95 МБ вместо ~190 МБ
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_mood_acc": best_acc,
                "config": cfg,
                "emotion_classes": EMOTIONS,
                "mood_classes": MOODS,
            }, best_path)
            print(f"  ✓ лучшая модель (val mood acc = {best_acc:.4f})")

        print(f"Epoch [{epoch:02d}/{cfg['num_epochs']}] "
              f"train loss {tr['loss']:.4f} mood {tr['acc_mood']:.3f} emo {tr['acc_emotion']:.3f} || "
              f"val loss {va['loss']:.4f} mood {va['acc_mood']:.3f} emo {va['acc_emotion']:.3f}")

    # ---------------- графики обучения ----------------
    fig = plot_curves(history)
    fig.savefig(os.path.join(cfg["output_dir"], "training_curves.png"), dpi=150)
    if logger:
        logger.report_matplotlib_figure("Training curves", "CNN", fig, iteration=cfg["num_epochs"],
                                        report_interactive=True)
    plt.close(fig)
    with open(os.path.join(cfg["output_dir"], "history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    # ---------------- тест на лучшей модели ----------------
    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    y_m, p_m, y_e, p_e = evaluate_test(model, test_loader, device)

    test_metrics = {
        "test_mood_acc": float((y_m == p_m).mean()),
        "test_mood_f1_macro": float(f1_score(y_m, p_m, average="macro", labels=list(range(len(MOODS))), zero_division=0)),
        "test_emotion_acc": float((y_e == p_e).mean()),
        "best_val_mood_acc": float(best_acc),
        "best_epoch": int(ckpt["epoch"]),
    }
    print("\n=== Тест ===")
    print(json.dumps(test_metrics, indent=2, ensure_ascii=False))
    report_txt = classification_report(y_m, p_m, labels=list(range(len(MOODS))),
                                       target_names=MOODS, zero_division=0)
    print(report_txt)
    report_df = pd.DataFrame(classification_report(
        y_m, p_m, labels=list(range(len(MOODS))), target_names=MOODS,
        zero_division=0, output_dict=True)).T.round(3)

    cm = confusion_matrix(y_m, p_m, labels=list(range(len(MOODS))))
    fig_cm, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=MOODS, yticklabels=MOODS, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix — Mood (test)")
    fig_cm.tight_layout()
    fig_cm.savefig(os.path.join(cfg["output_dir"], "confusion_matrix.png"), dpi=150)
    plt.close(fig_cm)

    with open(os.path.join(cfg["output_dir"], "test_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=2)
    report_df.to_csv(os.path.join(cfg["output_dir"], "classification_report.csv"))

    if logger:
        # ClearML строит confusion matrix интерактивно (вкладка PLOTS)
        logger.report_confusion_matrix("Confusion Matrix", "Mood (test)", matrix=cm,
                                       iteration=cfg["num_epochs"], xaxis="Predicted", yaxis="True",
                                       xlabels=MOODS, ylabels=MOODS)
        logger.report_table("Classification report", "Mood (test)", iteration=cfg["num_epochs"],
                            table_plot=report_df.reset_index().rename(columns={"index": "class"}))
        for k, v in test_metrics.items():
            logger.report_single_value(k, v)
        task.upload_artifact("best_mood_cnn", artifact_object=best_path)
        task.upload_artifact("test_metrics", artifact_object=test_metrics)
        task.upload_artifact("classification_report", artifact_object=report_df)
        task.flush(wait_for_uploads=True)
        task.close()

    print(f"\nГотово. Веса: {best_path}")


if __name__ == "__main__":
    main()
