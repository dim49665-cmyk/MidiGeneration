### 🎨 → 🎵 MidiGeneration

Ссылка на демонстрацию работы программы https://disk.yandex.ru/d/Lo7b7_xoVQUqpg

**Генерация MIDI-мелодий по настроению входного изображения.** Учебный ML-проект: две нейросети, соединённые в один пайплайн `изображение → настроение → последовательность MIDI-токенов → .mid`.

| Компонент | Описание |
| ------ | ------ |
| **Модель 1** | `MoodCNN` (ResNet50, ArtEmis v2.0 + WikiArt) — эмоция, укрупнённое настроение и 64-мерный эмбеддинг |
| **Модель 2** | `MoodConditionedLSTM` (Lakh MIDI Dataset) — генерация мелодии с условием на настроение |
| **Трекинг** | ClearML, проект `MidiGeneration` |
| **Интерфейс** | Gradio (`src/app.py`) и CLI (`src/pipeline.py`) |

---

#### Команда

| Участник | GitHub | Зона ответственности |
| ------ | ------ | ------ |
| Дмитрий Кузнецов | [@dim49665-cmyk](https://github.com/dim49665-cmyk) | Модель 1 (CNN), данные ArtEmis/WikiArt, сквозной пайплайн `pipeline.py` |
| Булат Халилов | [@khalilbulat](https://github.com/khalilbulat) | Модель 2 (LSTM + MIDI-токенизатор), веб-интерфейс `app.py`, документация |

---

#### Архитектура

```mermaid
flowchart LR
    IMG[Изображение 224×224×3] --> R[ResNet50<br/>ImageNet]
    R -->|2048| N[Neck<br/>2048→512→64]
    N -->|эмбеддинг 64| HE[Голова эмоций<br/>9 классов ArtEmis]
    N --> HM[Голова настроения<br/>6 классов]
    HM -->|happy / calm / sad /<br/>angry / scary / neutral| ME[Mood embedding 32]
    ME --> H0[h0, c0]
    ME --> L[LSTM 3×512]
    H0 --> L
    S[Затравка из лада<br/>настроения] --> L
    L --> O[Linear → 4327 токенов]
    O -->|top-k сэмплирование| T[NOTE_ON / NOTE_OFF /<br/>TIME_SHIFT]
    T --> MID[.mid]
```

**Модель 1 — MoodCNN** (`src/model_cnn.py`, `src/dataset_cnn.py`, `src/train_cnn.py`)
* **Backbone и обучение:** `ResNet50` (предобученные веса `IMAGENET1K_V2`), двухфазное обучение: эпохи 1–4 — обучаются только neck и выходные головы (backbone заморожен в режиме `eval()`, чтобы не искажать статистики BatchNorm), с 5-й эпохи backbone размораживается с `lr × 0.1` и дообучается со смешанной точностью AMP (`fp16`).
* **Neck:** `Linear(2048→512) → BN → ReLU → Dropout(0.5) → Linear(512→64) → BN → ReLU` — формирует 64-мерный эмбеддинг настроения.
* **Две головы и функция потерь:** классификация на 9 эмоций ArtEmis и 6 укрупнённых настроений (списки зафиксированы в `src/common.py`). Лосс: `0.6·CE(mood) + 0.4·CE(emotion)` с весами классов.
* **Маппинг эмоций в настроения:** `amusement`, `excitement` → **happy**; `contentment`, `awe` → **calm**; `sadness` → **sad**; `anger`, `disgust` → **angry**; `fear` → **scary**; `something else` → **neutral**.

**Модель 2 — MoodConditionedLSTM** (`src/model_lstm.py`, `src/tokenizer_midi.py`, `src/train_lstm.py`)
* **Событийная токенизация:** `NOTE_ON_{pitch}_{velocity}` (`128×32`), `NOTE_OFF_{pitch}` (`128`), `TIME_SHIFT_{i}` (`100` шагов по `20 мс`) + `<PAD>`, `<BOS>`, `<EOS>` — итоговый словарь из **4327 токенов**.
* **Архитектура сети:** вход LSTM — конкатенация эмбеддинга токена (`256`) и эмбеддинга настроения (`32`); вектор настроения также инициализирует `(h0, c0)`. Используются **3 слоя × 512**, `LayerNorm`, `Dropout(0.3)`.
* **Разметка MIDI:** метки настроения для треков Lakh MIDI получены по эвристике круга Рассела: темп определяет arousal; лад (профили Крумхансля), регистр и громкость — valence.
* **Генерация:** затравка из 3 нот в ладу настроения → авторегрессия с `temperature` и `top-k` → экспорт в `.mid` с темпом профиля (`happy` — 130, `angry` — 160, `neutral` — 100, `scary` — 80, `calm` — 70, `sad` — 60 BPM).

---

#### Структура репозитория

```text
MidiGeneration/
├── src/
│   ├── common.py          # классы эмоций/настроений, seed, устройство, init ClearML
│   ├── dataset_cnn.py     # ArtEmis + WikiArt → Dataset/DataLoader        (Д. Кузнецов)
│   ├── model_cnn.py       # MoodCNN                                        (Д. Кузнецов)
│   ├── train_cnn.py       # обучение CNN + ClearML                         (Д. Кузнецов)
│   ├── tokenizer_midi.py  # MIDI ↔ токены, анализ и piano roll             (Б. Халилов)
│   ├── dataset_lstm.py    # Lakh MIDI → токены + эвристика настроения      (Б. Халилов)
│   ├── model_lstm.py      # MoodConditionedLSTM + генерация                (Б. Халилов)
│   ├── train_lstm.py      # обучение LSTM + ClearML                        (Б. Халилов)
│   ├── pipeline.py        # image → mood → .mid                            (Д. Кузнецов)
│   └── app.py             # веб-интерфейс Gradio                           (Б. Халилов)
├── notebooks/             # исходные исследовательские ноутбуки
├── docs/
│   ├── report.pdf         # отчёт ClearML (графики встроены через Embed)
│   ├── task_log.xlsx      # журнал задач
│   └── CLEARML_GUIDE.md   # инструкция по ClearML
├── examples/              # примеры входных картинок и сгенерированных .mid
├── outputs/               # сюда помещаются веса из Releases (не коммитится в Git)
│   ├── cnn/best_mood_cnn.pth
│   └── lstm/best_midi_lstm.pth
├── generate_task_log.py   # генерирует docs/task_log.xlsx
├── requirements.txt
└── README.md
```

---

#### Установка (Windows, Python 3.11)

##### 0. Проверка и установка Python 3.11 (если ещё не установлен)
Проверьте, установлен ли Python 3.11:
py -3.11 --version
Если команда выводит No suitable Python runtime found (или py не найден), установите Python 3.11 одним из двух способов:

* Вариант А — одной командой через PowerShell (Windows 10/11):
  ```powershell
  winget install Python.Python.3.11
  ```
  *После установки обязательно закройте и заново откройте терминал (или VS Code).*

* Вариант Б — через официальный установщик:
  Скачайте Windows installer (64-bit) с официальной страницы релизов [Python 3.11.9](https://www.python.org/downloads/release/python-3119/), запустите установщик, убедитесь, что отмечена галочка py launcher (и при отсутствии других версий — Add python.exe to PATH), и нажмите Install Now.

```powershell
git clone [https://github.com/dim49665-cmyk/MidiGeneration.git](https://github.com/dim49665-cmyk/MidiGeneration.git)
cd MidiGeneration
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1

# 1) PyTorch:
# Вариант А — с CUDA 12.8 (для видеокарт NVIDIA RTX 50xx, в т.ч. RTX 5060 Ti):
pip install torch torchvision --index-url [https://download.pytorch.org/whl/cu128](https://download.pytorch.org/whl/cu128)
# Вариант Б — для запуска инференса на ПК/ноутбуке без видеокарты NVIDIA (CPU):
# pip install torch torchvision

# 2) Остальные зависимости
pip install -r requirements.txt

# 3) Проверка GPU (опционально)
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Если PowerShell запрещает запуск `Activate.ps1`: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

---

#### Предобученные веса (запуск без обучения)

Чтобы сразу запустить инференс (`src/pipeline.py`) или веб-интерфейс (`src/app.py`) без скачивания датасетов и повторного обучения, используйте готовые чекпойнты:

1. Перейдите в раздел **[Releases](https://github.com/dim49665-cmyk/MidiGeneration/releases)** данного репозитория (релиз **`v1.0.0`**).
2. Скачайте оба файла весов:
   * `best_mood_cnn.pth` (~95 МБ) — веса обученной модели `MoodCNN`;
   * `best_midi_lstm.pth` (~30–40 МБ) — веса обученной модели `MoodConditionedLSTM`.
3. Создайте в корне репозитория папки `outputs/cnn/` и `outputs/lstm/` и разложите файлы строго по следующим путям:
   * `outputs/cnn/best_mood_cnn.pth`
   * `outputs/lstm/best_midi_lstm.pth`

> **Примечания:**
> * Все словари токенов, энкодеры классов и конфигурации моделей уже сохранены внутри самих `.pth`-файлов — скачивать дополнительные файлы не нужно.
> * При загрузке весов используется `map_location=device`, поэтому модели автоматически работают как на GPU (CUDA), так и на CPU.
> * При запуске обучения `MoodCNN` с нуля базовые веса `ResNet50` (`IMAGENET1K_V2`) скачиваются автоматически библиотекой `torchvision`.

---

#### Данные

Датасеты в репозиторий **не** коммитятся (см. `.gitignore`), размещаются локально в `data/` (нужны только для обучения с нуля):

| Датасет | Где взять | Куда положить |
| ------ | ------ | ------ |
| ArtEmis v2.0 (аннотации) | https://www.artemisdataset-v2.org/ | `data/artemis_dataset_release_v2.csv` |
| WikiArt (изображения) | ссылка на странице ArtEmis | `data/wikiart/{art_style}/{painting}.jpg` |
| Lakh MIDI (LMD-full) | https://colinraffel.com/projects/lmd/ | `data/lmd_full/` |

```powershell
# распаковка LMD средствами Windows 10/11
tar -xzf lmd_full.tar.gz -C data
```

---

#### Обучение

Все команды запускаются **из корня репозитория** (импорты вида `src.…`).

```powershell
# Модель 1 — CNN (ClearML-задача «CNN-Mood-Classifier»)
python -m src.train_cnn --artemis-csv data\artemis_dataset_release_v2.csv --images-dir data\wikiart --epochs 17

# Модель 2 — LSTM (ClearML-задача «LSTM-MIDI-Generator»)
python -m src.train_lstm --midi-dir data\lmd_full --max-files 10000 --epochs 24
```

Полезные флаги:
* `--max-images N` (CNN) / `--max-files N` (LSTM) — обучение на подвыборке;
* `--clearml off` — без ClearML, `--clearml offline` — лог сохраняется локально;
* `--synthetic` (LSTM) — синтетические данные, **только для проверки запуска кода**.

Веса сохраняются в `outputs/cnn/best_mood_cnn.pth` и `outputs/lstm/best_midi_lstm.pth`, графики и метрики — рядом, а также в ClearML. Первый проход по LMD токенизирует файлы и кэширует их в `outputs/lstm/dataset_cache.pkl`; удалите кэш, если изменили `--max-files`.

---

#### Инференс и веб-интерфейс

Перед запуском убедитесь, что предобученные веса из **[Releases](https://github.com/dim49665-cmyk/MidiGeneration/releases)** помещены в `outputs/cnn/best_mood_cnn.pth` и `outputs/lstm/best_midi_lstm.pth`.

```powershell
# Сквозной пайплайн из командной строки
python -m src.pipeline --image examples\test4.jpg --out examples\test4.mid --seed 42

# Веб-интерфейс Gradio → [http://127.0.0.1:7860](http://127.0.0.1:7860)
python -m src.app
```

В веб-интерфейсе доступны: загрузка изображения → распределение вероятностей настроений → визуализация piano roll → кнопка скачивания `.mid`. Настроение можно переопределить вручную, также настраиваются `temperature`, `top-k`, длина последовательности и `seed`.

Использование из Python:

```python
from src.pipeline import ImageToMidiPipeline

pipe = ImageToMidiPipeline()            # веса загружаются из outputs/
r = pipe.run("photo.jpg", "photo.mid")
print(r.mood, r.emotion, r.mood_probs, r.embedding.shape)
```

---

#### Результаты

Эксперименты ClearML: проект **MidiGeneration** → `CNN-Mood-Classifier`, `LSTM-MIDI-Generator`. Полный отчёт с интерактивными графиками: [docs/report.pdf](docs/report.pdf).

**Модель 1 — MoodCNN** (тестовая выборка, ArtEmis)

| Метрика | Значение |
| ------ | ------ |
| Датасет | ArtEmis v2.0 + WikiArt (детали разбиения в `docs/report.pdf`) |
| Лучшая эпоха | 11 |
| Val Mood Accuracy (лучшая) | 0.3861 (38.61%) |
| Test Mood Accuracy (6 классов) | 0.3815 (38.15%) |
| Test Mood F1-macro | 0.2723 (27.23%) |
| Test Emotion Accuracy (9 классов) | 0.3065 (30.65%) |

**Модель 2 — MoodConditionedLSTM** (валидация, Lakh MIDI, 24 эпохи)

| Метрика | Значение |
| ------ | ------ |
| Выборка | Lakh MIDI (`--max-files 10000`, окна длиной 512; детали в `docs/report.pdf`) |
| Лучшая эпоха | 19 (из 24) |
| Train Loss / Val Loss (cross-entropy) | 1.5752 / 1.9606 |
| Train Perplexity / Val Perplexity | 4.83 / 7.10 |
| Train Token Accuracy / Val Token Accuracy | 0.5862 (58.62%) / 0.5092 (50.92%) |

Ориентир для сравнения: случайное угадывание даёт `≈ 0.1667` accuracy для 6 настроений, `≈ 0.1111` для 9 эмоций и `perplexity ≈ 4327` для словаря LSTM.

##### Примеры работы пайплайна

Полученные .mid файлы можно опробовать в любом виртуальном инструменте, либо же на сайте https://app.midiano.com/, просто перекинув получившийся файл на страницу сайта.

| Пример | Входное изображение | Сюжет | Ожидаемое настроение и эмоция | Темп профиля | Сгенерированная мелодия |
| ------ | ------ | ------ | ------ | ------ | ------ |
| `test4` | ![test4](examples/test4.jpg) | Кот с большими глазами на полу | `calm` / `happy` (`contentment` / `amusement`) | 70 / 130 BPM | [examples/test4.mid](examples/test4.mid) |
| `test6` | ![test6](examples/test6.jpg) | Страшная маска клоуна | `scary` (`fear`) | 80 BPM | [examples/test6.mid](examples/test6.mid) |

---

#### Ограничения и что можно улучшить

* Метки настроения для MIDI получены эвристикой (темп + лад + громкость), а не разметкой людей — это главный источник шума для Модели 2.
* LSTM получает от CNN только метку настроения; 64-мерный эмбеддинг сохраняется в `PipelineResult.embedding` и может стать условием генерации в следующей версии.
* Темп профиля применяется как растяжение времени при записи `.mid`, а не выучивается моделью.
* Перекрывающиеся ноты одной высоты не различимы в формате `NOTE_ON`/`NOTE_OFF`.

---

#### Лицензии данных

ArtEmis и WikiArt — только для некоммерческого исследовательского использования; Lakh MIDI Dataset — CC-BY 4.0.
