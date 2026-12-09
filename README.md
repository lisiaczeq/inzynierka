# Rozpoznawanie emocji z twarzy (FER)

Projekt inżynierski z zakresu wizji komputerowej realizujący detekcję twarzy oraz klasyfikację emocji w czasie rzeczywistym z wykorzystaniem biblioteki **PyTorch**, detektora **MTCNN** (`facenet-pytorch`) oraz sieci **ResNet-18** trenowanej na zbiorze **RAF-DB**.

## Funkcjonalności

- **Detekcja twarzy i punktów charakterystycznych:** Wykorzystanie modelu MTCNN (`facenet-pytorch`) do wyznaczania ramki ograniczającej (bounding box) oraz 5 kluczowych punktów twarzy (oczy, nos, kąciki ust).
- **Klasyfikacja 7 emocji podstawowych:** Model ResNet-18 (transfer learning z wag ImageNet) klasyfikujący wycięty obszar twarzy do jednej z 7 klas ze zbioru RAF-DB:
  1. Zaskoczenie (*Surprise*)
  2. Strach (*Fear*)
  3. Obrzydzenie (*Disgust*)
  4. Szczęście (*Happy*)
  5. Smutek (*Sad*)
  6. Złość (*Angry*)
  7. Neutralny (*Neutral*)
- **Demo w czasie rzeczywistym z wyborem trybu:** Obsługa strumienia wideo z kamery internetowej w OpenCV (`camera_demo.py`) z trzema trybami przydziału urządzeń (`--mode hybrid|gpu|cpu`, domyślnie tryb hybrydowy: MTCNN na CPU + ResNet-18 na GPU) oraz automatycznym trybem awaryjnym samej detekcji MTCNN przy braku pliku wag.
- **Zoptymalizowany trening:** Skrypt `train_baseline.py` wykorzystuje automatyczną mieszaną precyzję AMP (`FP16`), `pin_memory=True` i wielowątkowy `DataLoader`, zapisuje najlepszy checkpoint do `resnet18_rafdb.pth`, historię metryk do `training_history.json` oraz wykres `learning_curves.png` (300 DPI).
- **Ewaluacja, wykresy publikacyjne i tabele LaTeX:** Skrypt `generate_plots.py` generuje w jakości 300 DPI wykres rozkładu klas, znormalizowaną macierz pomyłek, wizualizację potoku MTCNN → ResNet-18, raport klasyfikacji `.txt` oraz tabelę `.tex` bez ponownego trenowania modelu.
- **Benchmark wydajności (CPU vs GPU vs Hybrydowy):** Skrypt `benchmark_fps.py` mierzy czas przetwarzania pojedynczej klatki `640×480 RGB` i przepustowość FPS z podziałem na etapy oraz eksportuje wykres słupkowy i tabelę LaTeX.

## Struktura projektu

```text
.
├── archive/
│   └── DATASET/                     # Zbiór danych RAF-DB (ignorowany przez Git)
│       ├── train/                   # Foldery klas treningowych (1..7)
│       └── test/                    # Foldery klas testowych (1..7)
├── wykresy/                         # Wygenerowane wykresy (300 DPI), raporty i tabele LaTeX
│   ├── rafdb_class_distribution.png # Rozkład liczności klas (Train vs Test)
│   ├── confusion_matrix_norm.png    # Znormalizowana macierz pomyłek
│   ├── mtcnn_pipeline_sample.png    # 3-panelowa wizualizacja potoku MTCNN -> ResNet-18
│   ├── classification_report.txt    # Pełny raport klasyfikacji
│   ├── metrics_table.tex            # Tabela metryk w formacie LaTeX (tabular)
│   ├── benchmark_fps.png            # Porównanie czasu przetwarzania i FPS
│   └── benchmark_table.tex          # Tabela benchmarku w formacie LaTeX (tabular)
├── camera_demo.py                   # Demo na żywo z kamery (domyślnie tryb hybrydowy)
├── train_baseline.py                # Zoptymalizowany skrypt trenujący ResNet-18 (AMP FP16)
├── generate_plots.py                # Ewaluacja modelu oraz generowanie wykresów i raportów
├── benchmark_fps.py                 # Benchmark latency/FPS (CPU vs GPU vs tryb hybrydowy)
├── resnet18_rafdb.pth               # Wagi wytrenowanego modelu (ignorowane przez Git)
├── README.md
└── .gitignore
```

## Wymagania i instalacja

1. Utwórz i aktywuj środowisko wirtualne:
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

2. Zainstaluj wymagane pakiety:
   ```powershell
   pip install torch torchvision facenet-pytorch opencv-python Pillow matplotlib scikit-learn numpy
   ```
   *(Dla przyspieszenia obliczeń na karcie graficznej NVIDIA zalecana jest instalacja wersji PyTorch ze wsparciem CUDA ze strony [pytorch.org](https://pytorch.org/)).*

## Przygotowanie danych

Umieść zbiór danych **RAF-DB** (w formacie kompatybilnym z `torchvision.datasets.ImageFolder`) w ścieżce:
- `./archive/DATASET/train/` (`12271` obrazów w 7 folderach klas)
- `./archive/DATASET/test/` (`3068` obrazów w 7 folderach klas)

## Uruchomienie

### 1. Trening modelu bazowego
Aby wytrenować sieć ResNet-18 na zbiorze RAF-DB z użyciem AMP (`FP16`), zapisać najlepsze wagi do `resnet18_rafdb.pth`, historię do `training_history.json` oraz krzywe uczenia do `learning_curves.png`:
```powershell
python train_baseline.py
```

### 2. Generowanie wykresów i raportów (bez ponownego trenowania)
Aby przeprowadzić pełną ewaluację istniejącego modelu `resnet18_rafdb.pth` i zapisać wykresy (300 DPI) oraz tabele w katalogu `wykresy/`:
```powershell
python generate_plots.py
```
Opcjonalnie z własnym zdjęciem do wizualizacji potoku MTCNN:
```powershell
python generate_plots.py --sample-image sciezka/do/zdjecia.jpg
```

### 3. Benchmark wydajności (CPU vs GPU vs tryb hybrydowy)
Aby zmierzyć czas przetwarzania pojedynczej klatki `640×480 RGB` (100 iteracji po 20 przebiegach rozgrzewkowych i 3-sekundowej pauzie stabilizacyjnej przed każdym trybem):
```powershell
python benchmark_fps.py
```
Opcjonalnie z własnym zdjęciem testowym:
```powershell
python benchmark_fps.py --image sciezka/do/zdjecia.jpg
```

### 4. Demo z kamerą internetową
Aby uruchomić detekcję twarzy i rozpoznawanie emocji na żywo z kamery (domyślnie tryb **gpu**):
```powershell
python camera_demo.py
```
Przełączanie trybu przydziału urządzeń:
```powershell
python camera_demo.py --mode hybrid   # Domyślny: MTCNN na CPU, ResNet-18 na GPU
python camera_demo.py --mode gpu      # Oba modele na CUDA
python camera_demo.py --mode cpu      # Oba modele na CPU
```
- Naciśnij klawisz **`q`** w oknie podglądu, aby zakończyć działanie programu.

## Wyniki (aktualny model i sprzęt)

### Metryki klasyfikacji na zbiorze testowym RAF-DB (`N = 3068`)
- **Overall Accuracy:** `76.47%`
- **Mean Diagonal Accuracy:** `64.34%`
- **Macro avg F1-score:** `0.6436`
- **Weighted avg F1-score:** `0.7614`

### Benchmark pojedynczej klatki (`640×480 RGB`, `NVIDIA GeForce GTX 1650 Ti`)
*(średnia ± odchylenie standardowe ze 100 iteracji po 20 przebiegach rozgrzewkowych i 3 s pauzy)*

| Konfiguracja | MTCNN [ms] | ResNet-18 [ms] | Razem [ms] | FPS |
| :--- | :---: | :---: | :---: | :---: |
| **CPU** | `45.05 ± 2.75` | `29.49 ± 1.97` | `74.53 ± 3.93` | `13.42` |
| **GPU (`NVIDIA GeForce GTX 1650 Ti`)** | `48.81 ± 7.94` | `7.39 ± 10.43` | `56.20 ± 16.08` | `17.79` |
| **Hybrydowy (`MTCNN: CPU, ResNet: GPU`)** | `45.56 ± 4.43` | `9.90 ± 5.47` | **`55.45 ± 7.11`** | **`18.03`** |
