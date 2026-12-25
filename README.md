# Rozpoznawanie emocji z twarzy (FER)

Projekt inżynierski z zakresu wizji komputerowej realizujący detekcję twarzy oraz klasyfikację emocji w czasie rzeczywistym z wykorzystaniem biblioteki **PyTorch**, detektora **MTCNN** (`facenet-pytorch`) oraz sieci **ResNet-18** dostrojonej na zbiorze **RAF-DB**.

## Funkcjonalności

- **Detekcja twarzy i punktów charakterystycznych:** Model MTCNN (`facenet-pytorch`) lokalizuje ramkę ograniczającą (*bounding box*) oraz 5 punktów kluczowych twarzy (środki oczu, nos, kąciki ust).
- **Klasyfikacja 7 emocji podstawowych:** Sieć ResNet-18 (transfer wiedzy z wag ImageNet) klasyfikuje wycięty obszar twarzy (`224×224 px`) do jednej z 7 klas ze zbioru RAF-DB:
  1. Zaskoczenie (*Surprise*)
  2. Strach (*Fear*)
  3. Obrzydzenie (*Disgust*)
  4. Szczęście (*Happy*)
  5. Smutek (*Sad*)
  6. Złość (*Angry*)
  7. Neutralny (*Neutral*)
- **Demo w czasie rzeczywistym (`camera_demo.py`):** Obsługa kamery internetowej w OpenCV z wyborem przydziału urządzeń (`--mode gpu|hybrid|cpu`, domyślnie `gpu`: oba modele na CUDA z automatycznym przejściem na CPU przy braku GPU) oraz trybem awaryjnym samej detekcji MTCNN przy braku pliku wag.
- **Trening modelu (`train_baseline.py`):** `15` epok w pełnej precyzji `FP32` ze stałym ziarnem (`seed = 42`), `Adam` (`lr = 0,0001`), `batch_size = 32`, `RandomHorizontalFlip`, kontrolą skończoności `torch.isfinite`, zapisem najlepszego punktu kontrolnego do `resnet18_rafdb.pth` (wg dokładności na zbiorze testowym `test_loader`), historii do `training_history.json` oraz krzywych uczenia do `learning_curves.png`. Opcjonalna flaga `--amp` włącza `AMP (FP16)`, jednak na `NVIDIA GeForce GTX 1650 Ti` (`torch 2.8.0+cu126`, `cuDNN 9.10.2`) prowadzi do wartości `NaN`.
- **Ewaluacja, benchmark i wykresy publikacyjne:**
  - `generate_plots.py` — ewaluacja na zbiorze testowym, macierz pomyłek, rozkład klas, wizualizacja potoku MTCNN → ResNet-18, raport `.txt` i tabela LaTeX (`wykresy/`).
  - `benchmark_fps.py` — pomiar czasu przetwarzania klatki `640×480 RGB` i przepustowości (`kl./s`) dla trybów CPU, GPU i hybrydowego z podziałem na etapy.
  - `generate_final_plots.py` — wersje publikacyjne do `wykresy_final/` (`14,0 cm`, `300 DPI`, polskie przecinki dziesiętne, bez tytułów wewnątrz rysunków).
- **Test jakościowy na żywo i raport środowiska:** `live_test.py` realizuje protokół oceny z kamerą (`20` prób na każdą z `7` klas w losowej kolejności) z zapisem do CSV i generowaniem macierzy pomyłek; `env_info.py` zapisuje specyfikację środowiska do `env_info.txt`.

## Struktura repozytorium

```text
.
├── camera_demo.py             # Aplikacja na żywo z kamery (domyślnie tryb gpu)
├── train_baseline.py          # Trening ResNet-18 (domyślnie FP32, seed=42, 15 epok)
├── generate_plots.py          # Ewaluacja modelu oraz generowanie wykresów i raportów (wykresy/)
├── benchmark_fps.py           # Benchmark opóźnień i kl./s (CPU vs GPU vs hybrydowy)
├── generate_final_plots.py    # Wykresy i tabele LaTeX w formacie publikacyjnym (wykresy_final/)
├── live_test.py               # Protokół testów jakościowych na żywo z kamerą
├── live_test_results.csv      # Wyniki przeprowadzonego testu na żywo (140 prób)
├── env_info.py                # Skrypt zbierający dane o środowisku i sprzęcie
├── env_info.txt               # Raport środowiska testowego i wersji bibliotek
├── training_history.json      # Historia metryk z 15 epok treningu FP32
├── requirements.txt           # Dokładne wersje pakietów Pythona
├── README.md
└── .gitignore
```

**Katalogi i pliki lokalne (ignorowane przez `.gitignore`):**
- `archive/DATASET/` — zbiór danych RAF-DB (`train/` i `test/`),
- `resnet18_rafdb.pth` — wagi wytrenowanego modelu ResNet-18,
- `wykresy/` — robocze wykresy, raport klasyfikacji i tabele LaTeX generowane przez `generate_plots.py` i `benchmark_fps.py`,
- `wykresy_final/` — finalne wykresy (`14,0 cm`, `300 DPI`) i tabele LaTeX generowane przez `generate_final_plots.py`.

## Środowisko i instalacja

Trening i testy wydajnościowe wykonano w środowisku: **Python 3.9.13**, **AMD Ryzen 5 4600H** (`6` rdzeni / `12` wątków), **16 GB RAM** (`15,42 GiB` widoczne dla OS), **NVIDIA GeForce GTX 1650 Ti (4 GB VRAM)**, **CUDA 12.6**, **cuDNN 9.10.2** (pełny raport w `env_info.txt`).

1. Utwórz i aktywuj środowisko wirtualne:
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

2. Zainstaluj pakiety z `requirements.txt` (wersja z CUDA 12.6):
   ```powershell
   pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu126
   ```
   *(Aby uruchomić projekt wyłącznie na CPU, zainstaluj pakiety bez `--extra-index-url` lub dobierz buildy CPU ze strony [pytorch.org](https://pytorch.org/)).*

> **Uwaga:** Plik wag `resnet18_rafdb.pth` nie jest przechowywany w repozytorium Git. Aby korzystać z klasyfikacji emocji, uruchom najpierw `python train_baseline.py` albo umieść plik `resnet18_rafdb.pth` w katalogu głównym. Bez pliku wag `camera_demo.py` przechodzi w tryb awaryjny samej detekcji twarzy MTCNN.

## Przygotowanie danych

Umieść zbiór danych **RAF-DB** (podzbiór pojedynczych etykiet w formacie `torchvision.datasets.ImageFolder`, foldery klas `1`–`7`) w katalogu:
- `./archive/DATASET/train/` (`12 271` obrazów)
- `./archive/DATASET/test/` (`3 068` obrazów)

## Uruchomienie

### 1. Trening modelu bazowego
```powershell
python train_baseline.py
```
Opcjonalne parametry:
```powershell
python train_baseline.py --seed 42
python train_baseline.py --amp   # Uwaga: na GTX 1650 Ti (torch 2.8.0+cu126 / cuDNN 9.10.2) powoduje NaN
```

### 2. Demo z kamerą internetową
```powershell
python camera_demo.py                # Domyślnie tryb gpu (MTCNN i ResNet-18 na CUDA)
python camera_demo.py --mode hybrid  # Eksperymentalny: MTCNN na CPU, ResNet-18 na GPU
python camera_demo.py --mode cpu     # Oba modele na CPU
```
Naciśnij klawisz **`q`** w oknie podglądu, aby zakończyć działanie aplikacji.

### 3. Ewaluacja, benchmark i wykresy publikacyjne
1. Wygeneruj metryki, wykresy robocze i tabele w katalogu `wykresy/`:
   ```powershell
   python generate_plots.py
   python generate_plots.py --sample-image sciezka/do/zdjecia.jpg   # własna próbka potoku MTCNN
   ```
2. Zmierz czas przetwarzania pojedynczej klatki `640×480 RGB` (`20` przebiegów rozgrzewkowych, `100` iteracji pomiarowych, `3 s` pauzy między trybami):
   ```powershell
   python benchmark_fps.py
   python benchmark_fps.py --image sciezka/do/zdjecia.jpg
   ```
3. Wygeneruj finalne wykresy i tabele LaTeX w katalogu `wykresy_final/` *(pełny tryb wymaga wcześniejszego utworzenia `wykresy/benchmark_table.tex` i `wykresy/metrics_table.tex`; tryb `--live-only` działa bezpośrednio na `live_test_results.csv`)*:
   ```powershell
   python generate_final_plots.py
   python generate_final_plots.py --live-only      # tylko macierz pomyłek z live_test_results.csv
   python generate_final_plots.py --pipeline-only  # tylko wizualizacja potoku MTCNN -> ResNet-18
   ```

### 4. Test jakościowy na żywo i raport środowiska
```powershell
python live_test.py   # 20 prób × 7 klas w losowej kolejności; SPACJA zapisuje próbę, q przerywa
python env_info.py    # zapisuje raport sprzętu i wersji bibliotek do env_info.txt
```

## Wyniki

### Klasyfikacja na zbiorze testowym RAF-DB (`N = 3 068`, `FP32`, `seed = 42`, epoka `13/15`)
- **Overall Accuracy:** `82,92%` (`2 544 / 3 068`)
- **Mean Diagonal Accuracy (`Macro Recall`):** `75,67%`
- **Macro avg F1-score:** `0,7526`
- **Weighted avg F1-score:** `0,8325`

### Benchmark pojedynczej klatki (`640×480 RGB`, `NVIDIA GeForce GTX 1650 Ti`)
*(średnia ± odchylenie standardowe ze `100` iteracji po `20` przebiegach rozgrzewkowych i `3 s` pauzy)*

| Konfiguracja | MTCNN [ms] | ResNet-18 [ms] | Razem [ms] | Przepustowość [kl./s] |
| :--- | :---: | :---: | :---: | :---: |
| **CPU** | `45,05 ± 2,75` | `29,49 ± 1,97` | `74,53 ± 3,93` | `13,42` |
| **GPU (`NVIDIA GeForce GTX 1650 Ti`)** | `48,81 ± 7,94` | `7,39 ± 10,43` | `56,20 ± 16,08` | `17,79` |
| **Hybrydowy (`MTCNN: CPU, ResNet: GPU`)** | `45,56 ± 4,43` | `9,90 ± 5,47` | **`55,45 ± 7,11`** | **`18,03`** |

### Test jakościowy na żywo (`live_test.py`, `N = 140`)
*(po `20` prób na każdą z `7` klas w losowej kolejności; dane w `live_test_results.csv`, macierz pomyłek można odtworzyć poleceniem `python generate_final_plots.py --live-only`)*

- **Trafność:** `77,9%` (`109 / 140`; 95% przedział ufności Wilsona: `70,3–83,9%`)
