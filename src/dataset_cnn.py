"""Подготовка данных ArtEmis v2.0 + WikiArt для Модели 1.

Автор: Дмитрий Кузнецов (dim49665-cmyk)

Ожидаемая структура:
    artemis_dataset_release_v2.csv   (столбцы art_style, painting, emotion, utterance, ...)
    wikiart/{art_style}/{painting}.jpg
"""
from __future__ import annotations

import os

import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.common import EMOTION2IDX, EMOTION_TO_MOOD, EMOTIONS, MOOD2IDX

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_transforms(img_size: int = 224):
    train_tf = transforms.Compose([
        transforms.Resize((img_size + 20, img_size + 20)),
        transforms.RandomCrop(img_size),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_tf, eval_tf


def load_artemis(csv_path: str, images_dir: str, max_images: int | None = None,
                 seed: int = 42) -> pd.DataFrame:
    """Одна строка на картину; метка — самая частая эмоция среди аннотаций."""
    df = pd.read_csv(csv_path)
    print(f"[ArtEmis] строк аннотаций: {len(df)}")
    df = df[df["emotion"].isin(EMOTIONS)]

    grouped = (
        df.groupby(["art_style", "painting"])["emotion"]
        .agg(lambda s: s.value_counts().index[0])
        .reset_index()
        .rename(columns={"emotion": "dominant_emotion"})
    )
    grouped["image_path"] = [
        os.path.join(images_dir, str(style).replace(" ", "_"), f"{painting}.jpg")
        for style, painting in zip(grouped["art_style"], grouped["painting"])
    ]
    exists = grouped["image_path"].map(os.path.exists)
    print(f"[ArtEmis] найдено изображений: {int(exists.sum())} / {len(grouped)}")
    grouped = grouped[exists].reset_index(drop=True)
    if grouped.empty:
        raise FileNotFoundError(
            f"Не найдено ни одного изображения в {images_dir}. Проверьте путь к WikiArt."
        )

    if max_images and len(grouped) > max_images:
        grouped = grouped.sample(n=max_images, random_state=seed).reset_index(drop=True)
        print(f"[ArtEmis] используем подвыборку: {max_images}")

    grouped["mood"] = grouped["dominant_emotion"].map(EMOTION_TO_MOOD)
    grouped["emotion_idx"] = grouped["dominant_emotion"].map(EMOTION2IDX).astype(int)
    grouped["mood_idx"] = grouped["mood"].map(MOOD2IDX).astype(int)
    return grouped


def split_dataframe(df: pd.DataFrame, val_split: float, test_split: float, seed: int = 42):
    """Стратифицированное разбиение train / val / test по настроению.

    Если какого-то класса слишком мало для стратификации — делим без неё.
    """
    holdout = val_split + test_split
    strat = df["mood"] if df["mood"].value_counts().min() >= 3 else None
    train_df, temp_df = train_test_split(df, test_size=holdout, stratify=strat, random_state=seed)
    strat2 = temp_df["mood"] if strat is not None and temp_df["mood"].value_counts().min() >= 2 else None
    val_df, test_df = train_test_split(
        temp_df, test_size=test_split / holdout, stratify=strat2, random_state=seed
    )
    return (train_df.reset_index(drop=True), val_df.reset_index(drop=True),
            test_df.reset_index(drop=True))


class ArtEmisDataset(Dataset):
    """Возвращает (image, emotion_idx, mood_idx)."""

    def __init__(self, df: pd.DataFrame, transform, img_size: int = 224):
        self.paths = df["image_path"].tolist()
        self.emotions = torch.tensor(df["emotion_idx"].values, dtype=torch.long)
        self.moods = torch.tensor(df["mood_idx"].values, dtype=torch.long)
        self.transform = transform
        self.img_size = img_size

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        try:
            image = Image.open(self.paths[idx]).convert("RGB")
        except Exception:
            image = Image.new("RGB", (self.img_size, self.img_size))  # повреждённый файл
        return self.transform(image), self.emotions[idx], self.moods[idx]


def build_loaders(train_df, val_df, test_df, img_size: int, batch_size: int):
    """На Windows num_workers=0 — самый надёжный вариант (нет проблем со spawn)."""
    train_tf, eval_tf = build_transforms(img_size)
    pin = torch.cuda.is_available()
    train_loader = DataLoader(
        ArtEmisDataset(train_df, train_tf, img_size), batch_size=batch_size,
        shuffle=True, num_workers=0, pin_memory=pin,
        drop_last=len(train_df) > batch_size,  # BatchNorm1d падает на батче из 1 элемента
    )
    val_loader = DataLoader(ArtEmisDataset(val_df, eval_tf, img_size), batch_size=batch_size,
                            shuffle=False, num_workers=0, pin_memory=pin)
    test_loader = DataLoader(ArtEmisDataset(test_df, eval_tf, img_size), batch_size=batch_size,
                             shuffle=False, num_workers=0, pin_memory=pin)
    return train_loader, val_loader, test_loader
