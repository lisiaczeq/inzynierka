from __future__ import annotations

import argparse
import csv
import json
import os
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
import torch
from torchvision import datasets, transforms
from facenet_pytorch import MTCNN

# Ponowne wykorzystanie funkcji ładowania modelu i ewaluacji bez uruchamiania benchmarku
import generate_plots


DATA_DIR = './archive/DATASET'
MODEL_PATH = 'resnet18_rafdb.pth'
HISTORY_PATH = 'training_history.json'
LIVE_CSV_PATH = 'live_test_results.csv'
SRC_DIR = 'wykresy'
OUT_DIR = 'wykresy_final'
SAMPLE_IMAGE_PATH = os.path.join(DATA_DIR, 'test', '7', 'test_2393_aligned.jpg')

CLASS_NAMES = generate_plots.CLASS_NAMES

# Stała szerokość rysunku 14,0 cm (5,5118 cala) przy 300 DPI -> 1653 px
FIG_W_CM = 14.0
FIG_W_IN = FIG_W_CM / 2.54
DPI = 300


def fmt_pl(value: float, decimals: int = 1) -> str:
    """Formatuje liczbę zmiennoprzecinkową z polskim przecinkiem dziesiętnym."""
    return f'{value:.{decimals}f}'.replace('.', ',')


def configure_thesis_style() -> None:
    """Ustawia styl typograficzny dopasowany do skali 1:1 przy szerokości 14 cm."""
    plt.rcParams.update({
        'figure.dpi': DPI,
        'savefig.dpi': DPI,
        'font.family': 'DejaVu Sans',
        'font.size': 8.5,
        'axes.labelsize': 9.2,
        'xtick.labelsize': 8.2,
        'ytick.labelsize': 8.2,
        'legend.fontsize': 8.0,
        'axes.edgecolor': '#333333',
        'axes.linewidth': 0.75,
    })


def convert_tex_decimals_to_pl(src_path: str, dst_path: str) -> tuple[str, str]:
    """Konwertuje kropki dziesiętne w liczbach na przecinki w tabeli LaTeX i zwraca (orig, new)."""
    with open(src_path, 'r', encoding='utf-8') as f:
        orig_text = f.read()
    new_text = re.sub(r'(\d)\.(\d)', r'\1,\2', orig_text)
    with open(dst_path, 'w', encoding='utf-8') as f:
        f.write(new_text)
    return orig_text, new_text


def parse_benchmark_tex(tex_path: str) -> list[dict[str, float | str]]:
    """Odczytuje zapisane wyniki benchmarku wyłącznie z pliku benchmark_table.tex."""
    if not os.path.exists(tex_path):
        raise FileNotFoundError(f'Brak pliku źródłowego benchmarku: {tex_path}')

    with open(tex_path, 'r', encoding='utf-8') as f:
        content = f.read()

    row_pattern = re.compile(
        r'^([^&\\%]+?)\s*&\s*'
        r'(\d+[.,]\d+)\s*\$\\pm\$\s*(\d+[.,]\d+)\s*&\s*'
        r'(\d+[.,]\d+)\s*\$\\pm\$\s*(\d+[.,]\d+)\s*&\s*'
        r'(\d+[.,]\d+)\s*\$\\pm\$\s*(\d+[.,]\d+)\s*&\s*'
        r'(\d+[.,]\d+)\s*\\\\',
        re.MULTILINE,
    )

    def to_float(s: str) -> float:
        return float(s.replace(',', '.'))

    rows: list[dict[str, float | str]] = []
    for match in row_pattern.finditer(content):
        rows.append({
            'label': match.group(1).strip(),
            'mtcnn_mean': to_float(match.group(2)),
            'mtcnn_std': to_float(match.group(3)),
            'resnet_mean': to_float(match.group(4)),
            'resnet_std': to_float(match.group(5)),
            'total_mean': to_float(match.group(6)),
            'total_std': to_float(match.group(7)),
            'fps': to_float(match.group(8)),
        })

    if not rows:
        raise RuntimeError(f'Nie udało się odczytać wierszy z tabeli: {tex_path}')
    return rows


def plot_confusion_matrix_final(y_true: np.ndarray, y_pred: np.ndarray, out_path: str) -> tuple[np.ndarray, float, float]:
    """Znormalizowana po wierszach macierz pomyłek (14 cm, 300 DPI, bez tytułu, przecinki)."""
    num_classes = len(CLASS_NAMES)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    cm_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    overall_acc = float((y_true == y_pred).mean() * 100.0)
    mean_diag_acc = float(np.diag(cm_norm).mean() * 100.0)

    fig, ax = plt.subplots(figsize=(FIG_W_IN, 4.75), layout='constrained')
    im = ax.imshow(cm_norm, interpolation='nearest', cmap='Blues', vmin=0.0, vmax=1.0)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.ax.yaxis.set_major_formatter(FuncFormatter(lambda val, _: f'{int(round(val * 100))}%'))
    cbar.ax.tick_params(labelsize=8.2)
    cbar.set_label('Odsetek predykcji w klasie rzeczywistej', rotation=270, labelpad=14, fontsize=9.0)

    ax.set_xticks(np.arange(num_classes))
    ax.set_yticks(np.arange(num_classes))
    ax.set_xticklabels(CLASS_NAMES, rotation=30, ha='right', fontsize=8.5)
    ax.set_yticklabels(CLASS_NAMES, fontsize=8.5)

    for i in range(num_classes):
        for j in range(num_classes):
            val = cm_norm[i, j]
            text_color = 'white' if val > 0.50 else '#111111'
            ax.text(
                j,
                i,
                f'{fmt_pl(val * 100.0, 1)}%',
                ha='center',
                va='center',
                color=text_color,
                fontsize=8.0,
                fontweight='semibold' if i == j else 'normal',
            )

    ax.set_xlabel('Klasa przewidziana', fontsize=9.5)
    ax.set_ylabel('Klasa rzeczywista', fontsize=9.5)

    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)
    return cm_norm, overall_acc, mean_diag_acc


def plot_live_confusion_matrix_final(csv_path: str, out_path: str) -> tuple[np.ndarray, int, float]:
    """Macierz pomyłek z testu na żywo (14 cm, 300 DPI, bez tytułu i bez 'Overall Accuracy', przecinki)."""
    class_to_idx = {name: i for i, name in enumerate(CLASS_NAMES)}
    y_true_list: list[int] = []
    y_pred_list: list[int] = []

    with open(csv_path, 'r', encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            target = row['emocja_docelowa'].strip()
            pred = row['emocja_przewidziana'].strip()
            if target not in class_to_idx or pred not in class_to_idx:
                raise ValueError(f'Nieznana etykieta klasy w {csv_path}: {target!r} -> {pred!r}')
            y_true_list.append(class_to_idx[target])
            y_pred_list.append(class_to_idx[pred])

    y_true = np.array(y_true_list, dtype=int)
    y_pred = np.array(y_pred_list, dtype=int)
    num_classes = len(CLASS_NAMES)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    row_sums = cm.sum(axis=1)
    cm_norm = cm.astype(np.float64) / np.maximum(row_sums[:, None], 1)
    acc_pct = float((y_true == y_pred).mean() * 100.0)

    fig, ax = plt.subplots(figsize=(FIG_W_IN, 4.75), layout='constrained')
    im = ax.imshow(cm_norm, interpolation='nearest', cmap='Blues', vmin=0.0, vmax=1.0)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.ax.yaxis.set_major_formatter(FuncFormatter(lambda val, _: f'{int(round(val * 100))}%'))
    cbar.ax.tick_params(labelsize=8.2)
    cbar.set_label('Odsetek predykcji w klasie docelowej', rotation=270, labelpad=14, fontsize=9.0)

    ax.set_xticks(np.arange(num_classes))
    ax.set_yticks(np.arange(num_classes))
    ax.set_xticklabels(CLASS_NAMES, rotation=30, ha='right', fontsize=8.5)
    ax.set_yticklabels(CLASS_NAMES, fontsize=8.5)

    for i in range(num_classes):
        for j in range(num_classes):
            val = cm_norm[i, j]
            text_color = 'white' if val > 0.50 else '#111111'
            ax.text(
                j,
                i,
                f'{fmt_pl(val * 100.0, 1)}%\n({int(cm[i, j])}/{int(row_sums[i])})',
                ha='center',
                va='center',
                color=text_color,
                fontsize=7.8,
                fontweight='semibold' if i == j else 'normal',
                linespacing=1.15,
            )

    ax.set_xlabel('Klasa przewidziana', fontsize=9.5)
    ax.set_ylabel('Klasa docelowa', fontsize=9.5)

    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)
    return cm, len(y_true), acc_pct


def plot_learning_curves_final(history: dict, out_path: str) -> None:
    """2-panelowe krzywe uczenia z training_history.json (14 cm, 300 DPI, bez suptitle, przecinki)."""
    epochs = list(range(1, len(history['train_loss']) + 1))
    xticks = [e for e in epochs if e % 2 == 1] or epochs

    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(FIG_W_IN, 2.75), layout='constrained')

    # Panel (a): Funkcja straty
    ax_loss.plot(epochs, history['train_loss'], label='Trening', color='#1f77b4', linewidth=1.6, marker='o', markersize=3.2)
    ax_loss.plot(epochs, history['test_loss'], label='Test', color='#d62728', linewidth=1.6, linestyle='--', marker='o', markersize=3.2)
    ax_loss.set_title('(a)', loc='left', fontsize=9.0, fontweight='bold', pad=4)
    ax_loss.set_xlabel('Epoka', fontsize=9.2)
    ax_loss.set_ylabel('Strata (Cross-Entropy)', fontsize=9.2)
    ax_loss.set_xticks(xticks)
    ax_loss.tick_params(labelsize=8.2)
    ax_loss.yaxis.set_major_formatter(FuncFormatter(lambda val, _: fmt_pl(val, 1)))
    ax_loss.grid(True, linestyle='--', alpha=0.4)
    ax_loss.spines['top'].set_visible(False)
    ax_loss.spines['right'].set_visible(False)
    ax_loss.legend(frameon=True, facecolor='white', edgecolor='#cccccc', fontsize=8.0)

    # Panel (b): Dokładność
    ax_acc.plot(epochs, history['train_acc'], label='Trening', color='#1f77b4', linewidth=1.6, marker='o', markersize=3.2)
    ax_acc.plot(epochs, history['test_acc'], label='Test', color='#2ca02c', linewidth=1.6, linestyle='--', marker='o', markersize=3.2)
    best_ep = history.get('best_epoch')
    if best_ep is not None and 1 <= best_ep <= len(epochs):
        best_acc = history['test_acc'][best_ep - 1]
        ax_acc.axvline(x=best_ep, color='#2ca02c', linestyle=':', alpha=0.7, linewidth=1.1)
        ax_acc.scatter(
            [best_ep],
            [best_acc],
            color='#14532d',
            zorder=5,
            s=28,
            label=f'Najlepsza epoka ({best_ep}: {fmt_pl(best_acc, 2)}%)',
        )

    ax_acc.set_title('(b)', loc='left', fontsize=9.0, fontweight='bold', pad=4)
    ax_acc.set_xlabel('Epoka', fontsize=9.2)
    ax_acc.set_ylabel('Dokładność [%]', fontsize=9.2)
    ax_acc.set_ylim(51, 101)
    ax_acc.set_xticks(xticks)
    ax_acc.tick_params(labelsize=8.2)
    ax_acc.grid(True, linestyle='--', alpha=0.4)
    ax_acc.spines['top'].set_visible(False)
    ax_acc.spines['right'].set_visible(False)
    ax_acc.legend(frameon=True, facecolor='white', edgecolor='#cccccc', fontsize=8.0, loc='lower right')

    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)


def plot_class_distribution_final(
    train_dataset: datasets.ImageFolder,
    test_dataset: datasets.ImageFolder,
    out_path: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Zgrupowany wykres słupkowy rozkładu klas RAF-DB (14 cm, 300 DPI, bez tytułu)."""
    num_classes = len(CLASS_NAMES)
    train_counts = np.bincount(train_dataset.targets, minlength=num_classes)
    test_counts = np.bincount(test_dataset.targets, minlength=num_classes)

    x = np.arange(num_classes)
    width = 0.39

    fig, ax = plt.subplots(figsize=(FIG_W_IN, 3.25), layout='constrained')
    bars_train = ax.bar(
        x - width / 2,
        train_counts,
        width,
        label=f'Zbiór treningowy (N = {len(train_dataset)})',
        color='#2b5c8f',
        edgecolor='#1a365d',
        linewidth=0.6,
        zorder=3,
    )
    bars_test = ax.bar(
        x + width / 2,
        test_counts,
        width,
        label=f'Zbiór testowy (N = {len(test_dataset)})',
        color='#d97724',
        edgecolor='#8c460c',
        linewidth=0.6,
        zorder=3,
    )

    max_val = max(int(train_counts.max()), int(test_counts.max()))
    ax.set_ylim(0, max_val * 1.18)
    ax.grid(axis='y', linestyle='--', alpha=0.4, zorder=0)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    for bars in (bars_train, bars_test):
        for bar in bars:
            h = int(bar.get_height())
            ax.annotate(
                f'{h}',
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 2.5),
                textcoords='offset points',
                ha='center',
                va='bottom',
                fontsize=8.0,
                color='#111111',
            )

    ax.set_xlabel('Klasa emocji', fontsize=9.2)
    ax.set_ylabel('Liczba obrazów', fontsize=9.2)
    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES, rotation=24, ha='right', fontsize=8.5)
    ax.tick_params(axis='y', labelsize=8.2)
    ax.legend(frameon=True, facecolor='white', edgecolor='#cccccc', fontsize=8.2, loc='upper right')

    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)
    return train_counts, test_counts


def plot_benchmark_final(rows: list[dict[str, float | str]], out_path: str) -> None:
    """Skumulowany wykres słupkowy benchmarku wyłącznie z zapisanych wartości (14 cm, 300 DPI, bez tytułu)."""
    def short_label(raw: str) -> str:
        if raw.startswith('GPU'):
            return 'GPU\n(GTX 1650 Ti)'
        if raw.startswith('Hybrydowy'):
            return 'Hybrydowy\n(MTCNN: CPU,\nResNet-18: GPU)'
        return raw

    labels = [short_label(str(r['label'])) for r in rows]
    mtcnn_vals = np.array([float(r['mtcnn_mean']) for r in rows])
    resnet_vals = np.array([float(r['resnet_mean']) for r in rows])
    totals = np.array([float(r['total_mean']) for r in rows])
    fps_vals = np.array([float(r['fps']) for r in rows])

    x = np.arange(len(rows))
    width = 0.46
    max_total = float(totals.max())

    fig, ax = plt.subplots(figsize=(FIG_W_IN, 3.60), layout='constrained')
    ax.bar(x, mtcnn_vals, width, label='MTCNN (detekcja i wycięcie)', color='#2b5c8f', edgecolor='#1a365d', linewidth=0.6, zorder=3)
    ax.bar(x, resnet_vals, width, bottom=mtcnn_vals, label='ResNet-18 (tensor + inferencja)', color='#d97724', edgecolor='#8c460c', linewidth=0.6, zorder=3)

    ax.set_ylim(0, max_total * 1.32)
    ax.set_xlim(-0.55, len(rows) - 0.30)
    ax.grid(axis='y', linestyle='--', alpha=0.4, zorder=0)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    for i in range(len(rows)):
        m_val, r_val, t_val, fps = mtcnn_vals[i], resnet_vals[i], totals[i], fps_vals[i]
        ax.text(x[i], m_val / 2.0, f'{fmt_pl(m_val, 1)} ms', ha='center', va='center', color='white', fontsize=8.0, fontweight='semibold', zorder=5)

        if r_val >= max_total * 0.125:
            ax.text(x[i], m_val + r_val / 2.0, f'{fmt_pl(r_val, 1)} ms', ha='center', va='center', color='white', fontsize=8.0, fontweight='semibold', zorder=5)
        else:
            ax.annotate(
                f'{fmt_pl(r_val, 1)} ms',
                xy=(x[i] + width / 2.0, m_val + r_val / 2.0),
                xytext=(x[i] + width / 2.0 + 0.08, m_val + r_val / 2.0 + 5.5),
                ha='left',
                va='center',
                fontsize=8.0,
                fontweight='semibold',
                color='#8c460c',
                arrowprops=dict(arrowstyle='-', color='#8c460c', lw=0.8),
                zorder=5,
            )

        ax.text(
            x[i],
            t_val + max_total * 0.035,
            f'{fmt_pl(t_val, 1)} ms\n({fmt_pl(fps, 1)} kl./s)',
            ha='center',
            va='bottom',
            fontsize=8.3,
            fontweight='bold',
            color='#111111',
            zorder=5,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.tick_params(axis='y', labelsize=8.2)
    ax.set_ylabel('Średni czas klatki [ms]', fontsize=9.2)
    ax.legend(frameon=True, facecolor='white', edgecolor='#cccccc', fontsize=8.0, loc='upper right')

    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)


def plot_mtcnn_pipeline_final(
    model: torch.nn.Module,
    transform_test: transforms.Compose,
    device: torch.device,
    sample_path: str,
    out_path: str,
) -> tuple[float, np.ndarray]:
    """3-panelowa wizualizacja potoku dla test_0009_aligned.jpg (14 cm, 300 DPI, bez tytułu, przecinki)."""
    mtcnn = MTCNN(keep_all=False, device=device)
    pil_img = Image.open(sample_path).convert('RGB')
    boxes, probs, landmarks = mtcnn.detect(pil_img, landmarks=True)
    if boxes is None or len(boxes) == 0 or probs[0] is None:
        raise RuntimeError(f'MTCNN nie wykrył twarzy na {sample_path}')

    box = boxes[0]
    det_prob = float(probs[0])
    lm = landmarks[0]
    x1, y1, x2, y2 = generate_plots._clamp_box(box, pil_img.width, pil_img.height)
    face_crop = pil_img.crop((x1, y1, x2, y2)).resize((224, 224), Image.BILINEAR)

    tensor = transform_test(face_crop).unsqueeze(0).to(device)
    with torch.no_grad():
        softmax_probs = torch.softmax(model(tensor)[0], dim=0).cpu().numpy()

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(FIG_W_IN, 2.35),
        gridspec_kw={'width_ratios': [0.95, 0.95, 1.55]},
        layout='constrained',
    )

    ax0 = axes[0]
    ax0.imshow(pil_img)
    rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=1.6, edgecolor='#16a34a', facecolor='none')
    ax0.add_patch(rect)
    ax0.scatter(lm[:, 0], lm[:, 1], s=18, c='#ef4444', edgecolors='white', linewidths=0.5, zorder=5)
    ax0.text(
        0.04,
        0.95,
        f'{fmt_pl(det_prob * 100.0, 1)}%',
        transform=ax0.transAxes,
        va='top',
        ha='left',
        fontsize=8.0,
        color='white',
        fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.18', facecolor='#16a34a', alpha=0.88, edgecolor='none'),
    )
    ax0.set_title('(a)', loc='left', fontsize=9.0, fontweight='bold', pad=3)
    ax0.axis('off')

    ax1 = axes[1]
    ax1.imshow(face_crop)
    ax1.set_title('(b)', loc='left', fontsize=9.0, fontweight='bold', pad=3)
    ax1.axis('off')

    ax2 = axes[2]
    y_pos = np.arange(len(CLASS_NAMES))
    probs_pct = softmax_probs * 100.0
    top_idx = int(np.argmax(probs_pct))
    colors = ['#1e3a8a' if i == top_idx else '#64748b' for i in range(len(CLASS_NAMES))]

    bars = ax2.barh(y_pos, probs_pct, color=colors, edgecolor='#1e293b', linewidth=0.5, height=0.64, zorder=3)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(CLASS_NAMES, fontsize=8.0)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 140)
    ax2.set_xticks([0, 50, 100])
    ax2.tick_params(axis='x', labelsize=8.0)
    ax2.grid(axis='x', linestyle='--', alpha=0.4, zorder=0)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)

    for idx, bar in enumerate(bars):
        val = probs_pct[idx]
        ax2.text(
            val + 2.5,
            bar.get_y() + bar.get_height() / 2,
            f'{fmt_pl(val, 1)}%',
            va='center',
            ha='left',
            fontsize=8.0,
            fontweight='bold' if idx == top_idx else 'normal',
            color='#0f172a',
        )

    ax2.set_xlabel('Prawdopodobieństwo [%]', fontsize=8.6)
    ax2.set_title('(c)', loc='left', fontsize=9.0, fontweight='bold', pad=3)

    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)
    return det_prob, probs_pct


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Generuje wykresy i tabele w formacie publikacyjnym do katalogu wykresy_final/.'
    )
    parser.add_argument(
        '--live-only',
        action='store_true',
        help='Generuje wyłącznie live_confusion_matrix.png na podstawie live_test_results.csv.',
    )
    parser.add_argument(
        '--pipeline-only',
        action='store_true',
        help='Generuje wyłącznie mtcnn_pipeline_sample.png dla SAMPLE_IMAGE_PATH.',
    )
    args = parser.parse_args()

    configure_thesis_style()
    os.makedirs(OUT_DIR, exist_ok=True)

    if args.live_only:
        out_live = os.path.join(OUT_DIR, 'live_confusion_matrix.png')
        cm_live, n_live, acc_live = plot_live_confusion_matrix_final(LIVE_CSV_PATH, out_live)
        diag_summary = ', '.join(
            f'{CLASS_NAMES[i]}: {int(cm_live[i, i])}/{int(cm_live[i].sum())}'
            for i in range(len(CLASS_NAMES))
        )
        print(
            f'[OK] live_confusion_matrix.png | N={n_live} | '
            f'poprawne={int(np.trace(cm_live))}/{n_live} ({fmt_pl(acc_live, 2)}%) | {diag_summary}'
        )
        return

    if args.pipeline_only:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        transform_test = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        model = generate_plots.build_resnet18(MODEL_PATH, device)
        det_prob, probs_pct = plot_mtcnn_pipeline_final(
            model, transform_test, device, SAMPLE_IMAGE_PATH, os.path.join(OUT_DIR, 'mtcnn_pipeline_sample.png')
        )
        top_idx = int(np.argmax(probs_pct))
        print(
            f'[OK] mtcnn_pipeline_sample.png | {os.path.basename(SAMPLE_IMAGE_PATH)} | '
            f'MTCNN={fmt_pl(det_prob * 100, 1)}% | top={CLASS_NAMES[top_idx]} ({fmt_pl(float(probs_pct[top_idx]), 1)}%)'
        )
        return

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    transform_test = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_dataset = datasets.ImageFolder(root=os.path.join(DATA_DIR, 'train'), transform=transform_test)
    test_dataset = datasets.ImageFolder(root=os.path.join(DATA_DIR, 'test'), transform=transform_test)
    model = generate_plots.build_resnet18(MODEL_PATH, device)

    # 1. Macierz pomyłek
    y_true, y_pred = generate_plots.evaluate_test_set(model, test_dataset, device)
    cm_norm, overall_acc, mean_diag_acc = plot_confusion_matrix_final(
        y_true, y_pred, os.path.join(OUT_DIR, 'confusion_matrix_norm.png')
    )
    print(f'[OK] confusion_matrix_norm.png | Overall={fmt_pl(overall_acc, 2)}% | MeanDiag={fmt_pl(mean_diag_acc, 2)}%')

    # 2. Krzywe uczenia z training_history.json
    with open(HISTORY_PATH, 'r', encoding='utf-8') as f:
        history = json.load(f)
    plot_learning_curves_final(history, os.path.join(OUT_DIR, 'learning_curves.png'))
    print(f"[OK] learning_curves.png | epochs={len(history['train_loss'])}, best={history['best_epoch']} ({fmt_pl(history['best_test_acc'], 2)}%)")

    # 3. Rozkład klas
    tr_cnt, te_cnt = plot_class_distribution_final(
        train_dataset, test_dataset, os.path.join(OUT_DIR, 'rafdb_class_distribution.png')
    )
    print(f'[OK] rafdb_class_distribution.png | Train={int(tr_cnt.sum())} | Test={int(te_cnt.sum())}')

    # 4. Benchmark FPS wyłącznie z wykresy/benchmark_table.tex (bez uruchamiania benchmarku!)
    bench_rows = parse_benchmark_tex(os.path.join(SRC_DIR, 'benchmark_table.tex'))
    plot_benchmark_final(bench_rows, os.path.join(OUT_DIR, 'benchmark_fps.png'))
    print(f'[OK] benchmark_fps.png | rows={len(bench_rows)} (tylko z zapisanego wykresy/benchmark_table.tex)')

    # 5. Wizualizacja potoku MTCNN -> ResNet-18 dla test_0009_aligned.jpg
    det_prob, probs_pct = plot_mtcnn_pipeline_final(
        model, transform_test, device, SAMPLE_IMAGE_PATH, os.path.join(OUT_DIR, 'mtcnn_pipeline_sample.png')
    )
    print(f'[OK] mtcnn_pipeline_sample.png | {os.path.basename(SAMPLE_IMAGE_PATH)} | MTCNN={fmt_pl(det_prob * 100, 1)}% | top={fmt_pl(float(probs_pct.max()), 1)}%')

    # 6. Tabele LaTeX z przecinkami dziesiętnymi + weryfikacja identyczności liczbowej
    for fname in ('metrics_table.tex', 'benchmark_table.tex'):
        orig_txt, new_txt = convert_tex_decimals_to_pl(
            os.path.join(SRC_DIR, fname),
            os.path.join(OUT_DIR, fname),
        )
        orig_nums = re.findall(r'\d+(?:\.\d+)?', orig_txt)
        new_nums = [s.replace(',', '.') for s in re.findall(r'\d+(?:,\d+)?', new_txt)]
        assert orig_nums == new_nums, f'Niezgodność liczbowa w {fname}!'
        print(f'[OK] {fname} | wszystkie tokeny liczbowe zgodne ({len(orig_nums)} liczb)')

    # 7. Krzyżowa weryfikacja re-ewaluacji vs classification_report.txt / metrics_table.tex
    report_dict = classification_report(
        y_true, y_pred, labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES, digits=4, output_dict=True, zero_division=0,
    )
    with open(os.path.join(OUT_DIR, 'metrics_table.tex'), 'r', encoding='utf-8') as f:
        metrics_pl = f.read()
    assert f'{fmt_pl(overall_acc, 2)}\\%' in metrics_pl
    assert f'{fmt_pl(mean_diag_acc, 2)}\\%' in metrics_pl
    for cname in CLASS_NAMES:
        m = report_dict[cname]
        expected_row = (
            f"{cname} & {fmt_pl(m['precision'], 4)} & {fmt_pl(m['recall'], 4)} & "
            f"{fmt_pl(m['f1-score'], 4)} & {int(m['support'])} \\\\"
        )
        assert expected_row in metrics_pl, f'Niezgodny wiersz dla {cname}: {expected_row}'
    print('[OK] Krzyżowa weryfikacja macierzy i metrics_table.tex: 100% zgodności')

    if os.path.exists(LIVE_CSV_PATH):
        out_live = os.path.join(OUT_DIR, 'live_confusion_matrix.png')
        cm_live, n_live, acc_live = plot_live_confusion_matrix_final(LIVE_CSV_PATH, out_live)
        print(
            f'[OK] live_confusion_matrix.png | N={n_live} | '
            f'poprawne={int(np.trace(cm_live))}/{n_live} ({fmt_pl(acc_live, 2)}%)'
        )


if __name__ == '__main__':
    main()
