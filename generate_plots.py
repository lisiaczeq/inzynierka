from __future__ import annotations

import argparse
import os
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from facenet_pytorch import MTCNN


# Konfiguracja projektu zgodna z train_baseline.py oraz camera_demo.py
DATA_DIR = './archive/DATASET'
MODEL_PATH = 'resnet18_rafdb.pth'
OUTPUT_DIR = 'wykresy'

CLASS_NAMES = [
    'Zaskoczenie',   # 0 -> folder '1' (Surprise)
    'Strach',        # 1 -> folder '2' (Fear)
    'Obrzydzenie',   # 2 -> folder '3' (Disgust)
    'Szczęście',     # 3 -> folder '4' (Happy)
    'Smutek',        # 4 -> folder '5' (Sad)
    'Złość',         # 5 -> folder '6' (Angry)
    'Neutralny',     # 6 -> folder '7' (Neutral)
]


def configure_academic_style() -> None:
    """Ustawia spójny, akademicki styl wykresów w rozdzielczości 300 DPI."""
    plt.rcParams.update({
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'font.family': 'DejaVu Sans',
        'font.size': 11,
        'axes.titlesize': 13,
        'axes.titleweight': 'bold',
        'axes.labelsize': 11,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 10,
        'axes.edgecolor': '#333333',
        'axes.linewidth': 0.8,
    })


def build_resnet18(model_path: str, device: torch.device) -> nn.Module:
    """Buduje architekturę ResNet-18 (7 klas) i wczytuje wytrenowane wagi."""
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    return model


def evaluate_test_set(
    model: nn.Module,
    test_dataset: datasets.ImageFolder,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Przeprowadza pełną ewaluację modelu na zbiorze testowym bez obliczania gradientów."""
    num_workers = min(4, os.cpu_count() or 1)
    test_loader = DataLoader(
        test_dataset,
        batch_size=64,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == 'cuda'),
    )

    all_preds = []
    all_targets = []

    model.eval()
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device, non_blocking=(device.type == 'cuda'))
            outputs = model(inputs)
            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.append(preds)
            all_targets.append(labels.numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_targets)
    return y_true, y_pred


def plot_class_distribution(
    train_dataset: datasets.ImageFolder,
    test_dataset: datasets.ImageFolder,
    output_path: str,
) -> None:
    """Generuje zgrupowany wykres słupkowy rozkładu klas w zbiorze Train i Test."""
    num_classes = len(CLASS_NAMES)
    train_counts = np.bincount(train_dataset.targets, minlength=num_classes)
    test_counts = np.bincount(test_dataset.targets, minlength=num_classes)

    x = np.arange(num_classes)
    width = 0.38

    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    bars_train = ax.bar(
        x - width / 2,
        train_counts,
        width,
        label=f'Zbiór treningowy (Train, N = {len(train_dataset)})',
        color='#2b5c8f',
        edgecolor='#1a365d',
        linewidth=0.7,
        zorder=3,
    )
    bars_test = ax.bar(
        x + width / 2,
        test_counts,
        width,
        label=f'Zbiór testowy (Test, N = {len(test_dataset)})',
        color='#d97724',
        edgecolor='#8c460c',
        linewidth=0.7,
        zorder=3,
    )

    max_val = max(int(train_counts.max()), int(test_counts.max()))
    ax.set_ylim(0, max_val * 1.16)
    ax.grid(axis='y', linestyle='--', alpha=0.45, zorder=0)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    for bars in (bars_train, bars_test):
        for bar in bars:
            height = int(bar.get_height())
            ax.annotate(
                f'{height}',
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 4),
                textcoords='offset points',
                ha='center',
                va='bottom',
                fontsize=9,
                fontweight='semibold',
                color='#222222',
            )

    ax.set_title('Rozkład liczności klas emocji w zbiorze RAF-DB (Train vs Test)', pad=14)
    ax.set_xlabel('Klasa emocji')
    ax.set_ylabel('Liczba obrazów')
    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES, rotation=20, ha='right')
    ax.legend(frameon=True, facecolor='white', edgecolor='#cccccc', loc='upper right')

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)


def plot_normalized_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: str,
) -> tuple[float, float]:
    """Generuje znormalizowaną po wierszach macierz pomyłek oraz zwraca Accuracy i Mean Diagonal Accuracy."""
    num_classes = len(CLASS_NAMES)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    cm_norm = cm.astype(np.float64) / row_sums

    overall_acc = float((y_true == y_pred).mean() * 100.0)
    mean_diag_acc = float(np.diag(cm_norm).mean() * 100.0)

    fig, ax = plt.subplots(figsize=(8.8, 7.6))
    im = ax.imshow(cm_norm, interpolation='nearest', cmap='Blues', vmin=0.0, vmax=1.0)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.yaxis.set_major_formatter(FuncFormatter(lambda val, _: f'{val * 100:.0f}%'))
    cbar.set_label('Odsetek predykcji w ramach klasy rzeczywistej', rotation=270, labelpad=18)

    ax.set_xticks(np.arange(num_classes))
    ax.set_yticks(np.arange(num_classes))
    ax.set_xticklabels(CLASS_NAMES, rotation=30, ha='right')
    ax.set_yticklabels(CLASS_NAMES)

    for i in range(num_classes):
        for j in range(num_classes):
            val = cm_norm[i, j]
            text_color = 'white' if val > 0.50 else '#111111'
            ax.text(
                j,
                i,
                f'{val * 100:.1f}%',
                ha='center',
                va='center',
                color=text_color,
                fontsize=9.5,
                fontweight='semibold' if i == j else 'normal',
            )

    ax.set_title(
        'Znormalizowana macierz pomyłek (ResNet-18, zbiór testowy RAF-DB)\n'
        f'Overall Accuracy: {overall_acc:.2f}%  |  Mean Diagonal Accuracy: {mean_diag_acc:.2f}%',
        pad=14,
    )
    ax.set_xlabel('Klasa przewidziana')
    ax.set_ylabel('Klasa rzeczywista')

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

    return overall_acc, mean_diag_acc


def save_classification_reports(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    overall_acc: float,
    mean_diag_acc: float,
    txt_path: str,
    tex_path: str,
) -> None:
    """Zapisuje raport klasyfikacji do pliku tekstowego oraz tabeli LaTeX (tabular)."""
    labels = list(range(len(CLASS_NAMES)))
    report_str = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0,
    )
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=CLASS_NAMES,
        digits=4,
        output_dict=True,
        zero_division=0,
    )

    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write('Raport klasyfikacji – ResNet-18 na zbiorze testowym RAF-DB\n')
        f.write('=' * 68 + '\n')
        f.write(f'Overall Accuracy:       {overall_acc:.2f}%\n')
        f.write(f'Mean Diagonal Accuracy: {mean_diag_acc:.2f}%\n')
        f.write('=' * 68 + '\n\n')
        f.write(report_str)
        f.write('\n')

    lines = [
        r'\begin{table}[htbp]',
        r'\centering',
        f'\\caption{{Metryki klasyfikacji modelu ResNet-18 na zbiorze testowym RAF-DB (Overall Accuracy: {overall_acc:.2f}\\%, Mean Diagonal Accuracy: {mean_diag_acc:.2f}\\%).}}',
        r'\label{tab:classification_metrics}',
        r'\begin{tabular}{|l|c|c|c|c|}',
        r'\hline',
        r'\textbf{Klasa / Średnia} & \textbf{Precision} & \textbf{Recall} & \textbf{F1-score} & \textbf{Support} \\',
        r'\hline',
    ]

    for cls_name in CLASS_NAMES:
        m = report_dict[cls_name]
        lines.append(
            f"{cls_name} & {m['precision']:.4f} & {m['recall']:.4f} & "
            f"{m['f1-score']:.4f} & {int(m['support'])} \\\\"
        )
        lines.append(r'\hline')

    lines.append(r'\hline')

    for key, label_tex in (('macro avg', r'\textbf{Macro avg}'), ('weighted avg', r'\textbf{Weighted avg}')):
        m = report_dict[key]
        lines.append(
            f"{label_tex} & {m['precision']:.4f} & {m['recall']:.4f} & "
            f"{m['f1-score']:.4f} & {int(m['support'])} \\\\"
        )
        lines.append(r'\hline')

    lines.extend([
        r'\end{tabular}',
        r'\end{table}',
        '',
    ])

    with open(tex_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))


def _clamp_box(box: np.ndarray, width: int, height: int) -> tuple[int, int, int, int]:
    x1 = max(0, int(round(box[0])))
    y1 = max(0, int(round(box[1])))
    x2 = min(width, int(round(box[2])))
    y2 = min(height, int(round(box[3])))
    return x1, y1, x2, y2


def select_sample_image(
    test_dataset: datasets.ImageFolder,
    mtcnn: MTCNN,
    model: nn.Module,
    transform_test: transforms.Compose,
    device: torch.device,
    sample_image_path: str | None = None,
) -> tuple[Image.Image, np.ndarray, float, np.ndarray, np.ndarray, Image.Image, str]:
    """Wybiera przykładowe zdjęcie, wykrywa twarz MTCNN i zwraca predykcje Softmax."""
    if sample_image_path is not None:
        if not os.path.exists(sample_image_path):
            raise FileNotFoundError(f'Nie znaleziono wskazanego pliku: {sample_image_path}')
        pil_img = Image.open(sample_image_path).convert('RGB')
        boxes, probs, landmarks = mtcnn.detect(pil_img, landmarks=True)
        if boxes is None or len(boxes) == 0 or probs[0] is None:
            raise RuntimeError(f'MTCNN nie wykrył twarzy na obrazie: {sample_image_path}')
        box = boxes[0]
        prob = float(probs[0])
        lm = landmarks[0]
        x1, y1, x2, y2 = _clamp_box(box, pil_img.width, pil_img.height)
        if x2 <= x1 or y2 <= y1:
            raise RuntimeError(f'Nieprawidłowy obszar twarzy na obrazie: {sample_image_path}')
        face_crop = pil_img.crop((x1, y1, x2, y2)).resize((224, 224), Image.BILINEAR)
        tensor = transform_test(face_crop).unsqueeze(0).to(device)
        with torch.no_grad():
            softmax_probs = torch.softmax(model(tensor)[0], dim=0).cpu().numpy()
        return pil_img, box, prob, lm, softmax_probs, face_crop, sample_image_path

    # Priorytetowo przeglądamy klasę 3 (Szczęście), następnie pozostałe klasy w zbiorze testowym
    prioritized = [s for s in test_dataset.samples if s[1] == 3]
    others = [s for s in test_dataset.samples if s[1] != 3]
    candidates = prioritized + others

    fallback = None
    for path, true_idx in candidates:
        pil_img = Image.open(path).convert('RGB')
        boxes, probs, landmarks = mtcnn.detect(pil_img, landmarks=True)
        if boxes is None or len(boxes) == 0 or probs[0] is None:
            continue
        prob = float(probs[0])
        if prob < 0.95:
            continue
        box = boxes[0]
        lm = landmarks[0]
        x1, y1, x2, y2 = _clamp_box(box, pil_img.width, pil_img.height)
        if x2 <= x1 or y2 <= y1:
            continue

        face_crop = pil_img.crop((x1, y1, x2, y2)).resize((224, 224), Image.BILINEAR)
        tensor = transform_test(face_crop).unsqueeze(0).to(device)
        with torch.no_grad():
            softmax_probs = torch.softmax(model(tensor)[0], dim=0).cpu().numpy()

        pred_idx = int(np.argmax(softmax_probs))
        pred_conf = float(softmax_probs[pred_idx])
        if fallback is None:
            fallback = (pil_img, box, prob, lm, softmax_probs, face_crop, path)
        if pred_idx == true_idx and pred_conf >= 0.80:
            return pil_img, box, prob, lm, softmax_probs, face_crop, path

    if fallback is not None:
        return fallback

    raise RuntimeError('Nie znaleziono w zbiorze testowym zdjęcia z poprawną detekcją MTCNN.')


def plot_mtcnn_pipeline_sample(
    pil_img: Image.Image,
    box: np.ndarray,
    det_prob: float,
    landmarks: np.ndarray,
    softmax_probs: np.ndarray,
    face_crop: Image.Image,
    sample_path: str,
    output_path: str,
) -> None:
    """Tworzy 3-panelową wizualizację potoku MTCNN -> wycięcie 224x224 -> Softmax ResNet-18."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), gridspec_kw={'width_ratios': [1.0, 1.0, 1.35]})

    # Panel (a): obraz oryginalny z ramką MTCNN i 5 punktami kluczowymi
    ax0 = axes[0]
    ax0.imshow(pil_img)
    x1, y1, x2, y2 = _clamp_box(box, pil_img.width, pil_img.height)
    rect = patches.Rectangle(
        (x1, y1),
        x2 - x1,
        y2 - y1,
        linewidth=2.2,
        edgecolor='#16a34a',
        facecolor='none',
    )
    ax0.add_patch(rect)
    ax0.scatter(
        landmarks[:, 0],
        landmarks[:, 1],
        s=42,
        c='#ef4444',
        edgecolors='white',
        linewidths=0.9,
        zorder=5,
    )
    ax0.text(
        0.03,
        0.96,
        f'MTCNN conf: {det_prob * 100:.1f}%',
        transform=ax0.transAxes,
        va='top',
        ha='left',
        fontsize=9,
        color='white',
        fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.25', facecolor='#16a34a', alpha=0.88, edgecolor='none'),
    )
    ax0.set_title('(a) Detekcja MTCNN (ramka + 5 punktów)')
    ax0.axis('off')

    # Panel (b): wycięty i przeskalowany obszar twarzy przed normalizacją
    ax1 = axes[1]
    ax1.imshow(face_crop)
    ax1.set_title('(b) Wycięta twarz (224×224 RGB)')
    ax1.axis('off')

    # Panel (c): poziomy wykres słupkowy rozkładu prawdopodobieństw Softmax
    ax2 = axes[2]
    y_pos = np.arange(len(CLASS_NAMES))
    probs_pct = softmax_probs * 100.0
    top_idx = int(np.argmax(probs_pct))
    colors = ['#1e3a8a' if i == top_idx else '#64748b' for i in range(len(CLASS_NAMES))]

    bars = ax2.barh(y_pos, probs_pct, color=colors, edgecolor='#1e293b', linewidth=0.6, height=0.65, zorder=3)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(CLASS_NAMES)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 118)
    ax2.grid(axis='x', linestyle='--', alpha=0.45, zorder=0)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)

    for idx, bar in enumerate(bars):
        val = probs_pct[idx]
        ax2.text(
            val + 1.8,
            bar.get_y() + bar.get_height() / 2,
            f'{val:.1f}%',
            va='center',
            ha='left',
            fontsize=9.5,
            fontweight='bold' if idx == top_idx else 'normal',
            color='#0f172a',
        )

    ax2.set_xlabel('Prawdopodobieństwo Softmax [%]')
    ax2.set_title(f'(c) Predykcja ResNet-18: {CLASS_NAMES[top_idx]} ({probs_pct[top_idx]:.1f}%)')

    fig.suptitle(
        f'Potok przetwarzania pojedynczej próbki ({os.path.basename(sample_path)})',
        fontsize=14,
        fontweight='bold',
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)


def prepare_benchmark_frame(sample_pil: Image.Image) -> Image.Image:
    """Tworzy realistyczną klatkę 640x480 RGB zawierającą twarz (ok. 220x220) do benchmarku MTCNN."""
    canvas = Image.new('RGB', (640, 480), color=(128, 128, 128))
    face_resized = sample_pil.resize((220, 220), Image.BILINEAR)
    offset_x = (640 - 220) // 2
    offset_y = (480 - 220) // 2
    canvas.paste(face_resized, (offset_x, offset_y))
    return canvas


def benchmark_device(
    bench_device: torch.device,
    model_path: str,
    bench_frame: Image.Image,
    warmup_runs: int = 15,
    timed_runs: int = 100,
) -> dict[str, float]:
    """Mierzy średni czas inferencji (ms) i FPS osobno dla MTCNN oraz ResNet-18."""
    is_cuda = bench_device.type == 'cuda'
    mtcnn_bench = MTCNN(keep_all=False, device=bench_device)
    resnet_bench = build_resnet18(model_path, bench_device)
    dummy_tensor = torch.randn(1, 3, 224, 224, device=bench_device)

    # Weryfikacja, że MTCNN wykrywa twarz na klatce testowej (pełne przejście P-Net, R-Net, O-Net)
    boxes, _, _ = mtcnn_bench.detect(bench_frame, landmarks=True)
    if boxes is None or len(boxes) == 0:
        raise RuntimeError(f'MTCNN nie wykrył twarzy na klatce benchmarkowej ({bench_device}).')

    with torch.no_grad():
        # Rozgrzewka
        for _ in range(warmup_runs):
            mtcnn_bench.detect(bench_frame, landmarks=True)
            resnet_bench(dummy_tensor)
        if is_cuda:
            torch.cuda.synchronize(bench_device)

        # Pomiar MTCNN
        mtcnn_times_ms = []
        for _ in range(timed_runs):
            if is_cuda:
                torch.cuda.synchronize(bench_device)
            t0 = time.perf_counter()
            mtcnn_bench.detect(bench_frame, landmarks=True)
            if is_cuda:
                torch.cuda.synchronize(bench_device)
            t1 = time.perf_counter()
            mtcnn_times_ms.append((t1 - t0) * 1000.0)

        # Pomiar ResNet-18
        resnet_times_ms = []
        for _ in range(timed_runs):
            if is_cuda:
                torch.cuda.synchronize(bench_device)
            t0 = time.perf_counter()
            resnet_bench(dummy_tensor)
            if is_cuda:
                torch.cuda.synchronize(bench_device)
            t1 = time.perf_counter()
            resnet_times_ms.append((t1 - t0) * 1000.0)

    mtcnn_mean = float(np.mean(mtcnn_times_ms))
    mtcnn_std = float(np.std(mtcnn_times_ms))
    resnet_mean = float(np.mean(resnet_times_ms))
    resnet_std = float(np.std(resnet_times_ms))
    total_mean = mtcnn_mean + resnet_mean

    return {
        'mtcnn_mean_ms': mtcnn_mean,
        'mtcnn_std_ms': mtcnn_std,
        'mtcnn_fps': 1000.0 / mtcnn_mean,
        'resnet_mean_ms': resnet_mean,
        'resnet_std_ms': resnet_std,
        'resnet_fps': 1000.0 / resnet_mean,
        'total_mean_ms': total_mean,
        'total_fps': 1000.0 / total_mean,
    }


def run_benchmarks(model_path: str, sample_pil: Image.Image) -> None:
    """Uruchamia benchmark wydajności na CUDA (jeśli dostępne) i CPU oraz wypisuje tabelę."""
    bench_frame = prepare_benchmark_frame(sample_pil)
    devices_to_test = []
    if torch.cuda.is_available():
        devices_to_test.append(('GPU (CUDA)', torch.device('cuda')))
    devices_to_test.append(('CPU', torch.device('cpu')))

    print('\n' + '=' * 78)
    print('BENCHMARK WYDAJNOŚCI POJEDYNCZEJ KLATKI (100 przebiegów po 15 rozgrzewkowych)')
    print('Wejście MTCNN: klatka 640x480 RGB | Wejście ResNet-18: tensor (1, 3, 224, 224)')
    if torch.cuda.is_available():
        print(f'Karta GPU: {torch.cuda.get_device_name(0)}')
    print('=' * 78)
    print(f"{'Urządzenie':<12} | {'Moduł':<18} | {'Latency [ms]':<18} | {'FPS':>8}")
    print('-' * 78)

    for label, dev in devices_to_test:
        res = benchmark_device(dev, model_path, bench_frame, warmup_runs=15, timed_runs=100)
        print(
            f"{label:<12} | {'MTCNN (detekcja)':<18} | "
            f"{res['mtcnn_mean_ms']:6.2f} +/- {res['mtcnn_std_ms']:5.2f}   | {res['mtcnn_fps']:8.2f}"
        )
        print(
            f"{label:<12} | {'ResNet-18 (klasyf.)':<18} | "
            f"{res['resnet_mean_ms']:6.2f} +/- {res['resnet_std_ms']:5.2f}   | {res['resnet_fps']:8.2f}"
        )
        print(
            f"{label:<12} | {'Razem (E2E)':<18} | "
            f"{res['total_mean_ms']:6.2f} ms          | {res['total_fps']:8.2f}"
        )
        print('-' * 78)


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Generuje wykresy publikacyjne, raporty oraz benchmark dla modelu ResNet-18 + MTCNN.'
    )
    parser.add_argument(
        '--sample-image',
        type=str,
        default=None,
        help='Opcjonalna ścieżka do własnego zdjęcia do wizualizacji potoku MTCNN (wykres #4).',
    )
    args = parser.parse_args()

    configure_academic_style()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Urządzenie ewaluacji: {device}')

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f'Brak pliku wag modelu: {MODEL_PATH}')

    transform_test = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_dataset = datasets.ImageFolder(root=os.path.join(DATA_DIR, 'train'), transform=transform_test)
    test_dataset = datasets.ImageFolder(root=os.path.join(DATA_DIR, 'test'), transform=transform_test)
    print(f'Załadowano RAF-DB: Train={len(train_dataset)}, Test={len(test_dataset)}, Klasy={train_dataset.classes}')

    model = build_resnet18(MODEL_PATH, device)
    print('Przeprowadzam ewaluację na zbiorze testowym...')
    y_true, y_pred = evaluate_test_set(model, test_dataset, device)

    # 1. Rozkład klas w zbiorze Train i Test
    dist_path = os.path.join(OUTPUT_DIR, 'rafdb_class_distribution.png')
    plot_class_distribution(train_dataset, test_dataset, dist_path)
    print(f'[OK] Zapisano: {dist_path}')

    # 2. Znormalizowana macierz pomyłek
    cm_path = os.path.join(OUTPUT_DIR, 'confusion_matrix_norm.png')
    overall_acc, mean_diag_acc = plot_normalized_confusion_matrix(y_true, y_pred, cm_path)
    print(f'[OK] Zapisano: {cm_path} (Overall Acc: {overall_acc:.2f}%, Mean Diag Acc: {mean_diag_acc:.2f}%)')

    # 3. Raport klasyfikacji TXT oraz tabela LaTeX
    txt_path = os.path.join(OUTPUT_DIR, 'classification_report.txt')
    tex_path = os.path.join(OUTPUT_DIR, 'metrics_table.tex')
    save_classification_reports(y_true, y_pred, overall_acc, mean_diag_acc, txt_path, tex_path)
    print(f'[OK] Zapisano: {txt_path} oraz {tex_path}')

    # 4. Wizualizacja 3-panelowa potoku MTCNN -> ResNet-18
    mtcnn = MTCNN(keep_all=False, device=device)
    sample_pil, box, det_prob, lm, softmax_probs, face_crop, sample_path = select_sample_image(
        test_dataset=test_dataset,
        mtcnn=mtcnn,
        model=model,
        transform_test=transform_test,
        device=device,
        sample_image_path=args.sample_image,
    )
    pipeline_path = os.path.join(OUTPUT_DIR, 'mtcnn_pipeline_sample.png')
    plot_mtcnn_pipeline_sample(
        pil_img=sample_pil,
        box=box,
        det_prob=det_prob,
        landmarks=lm,
        softmax_probs=softmax_probs,
        face_crop=face_crop,
        sample_path=sample_path,
        output_path=pipeline_path,
    )
    print(f'[OK] Zapisano: {pipeline_path}')

    # 5. Benchmark Latency & FPS (GPU CUDA + CPU)
    run_benchmarks(MODEL_PATH, sample_pil)


if __name__ == '__main__':
    main()
