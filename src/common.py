"""Общие константы и утилиты для обеих моделей.

Автор: Дмитрий Кузнецов (dim49665-cmyk)
"""
from __future__ import annotations

import os
import random

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Классы (фиксированный порядок!)
# LabelEncoder в исходном ноутбуке обучался только на тех классах, которые
# встретились в данных: на выборке из 60 картинок получилось 6 эмоций вместо 9,
# и число выходов модели зависело от выборки. Здесь списки зафиксированы,
# поэтому индексы классов одинаковы при обучении, в пайплайне и в app.py.
# ---------------------------------------------------------------------------
EMOTIONS: list[str] = [
    "amusement", "anger", "awe", "contentment", "disgust",
    "excitement", "fear", "sadness", "something else",
]

EMOTION_TO_MOOD: dict[str, str] = {
    "amusement": "happy",
    "excitement": "happy",
    "contentment": "calm",
    "awe": "calm",
    "sadness": "sad",
    "anger": "angry",
    "disgust": "angry",
    "fear": "scary",
    "something else": "neutral",
}

MOODS: list[str] = sorted(set(EMOTION_TO_MOOD.values()))  # angry, calm, happy, neutral, sad, scary
EMOTION2IDX = {e: i for i, e in enumerate(EMOTIONS)}
MOOD2IDX = {m: i for i, m in enumerate(MOODS)}

PROJECT_NAME = "MidiGeneration"


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        return torch.device("cuda")
    return torch.device("cpu")


def init_clearml(task_name: str, config: dict, mode: str = "on"):
    """Создаёт задачу ClearML и подключает гиперпараметры.

    mode: "on"      — обычный режим (нужен clearml-init),
          "offline" — всё пишется локально в ~/.clearml/cache/offline,
          "off"     — ClearML не используется (task=None, logger=None).

    Возвращает (task, logger). Параметры, изменённые через task.connect
    (например, при клонировании задачи в веб-интерфейсе), записываются обратно
    в config, поэтому дальше в коде используем именно config.
    """
    if mode == "off":
        return None, None
    from clearml import Task, Logger

    if mode == "offline":
        Task.set_offline(offline_mode=True)
    task = Task.init(
        project_name=PROJECT_NAME,
        task_name=task_name,
        reuse_last_task_id=False,
        auto_connect_frameworks={"pytorch": False},  # веса выгружаем сами, без автоснимков каждого torch.save
    )
    task.connect(config, name="CONFIG")
    return task, Logger.current_logger()
