from __future__ import annotations

import argparse
import gc
import os
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms
from facenet_pytorch import MTCNN


# Konfiguracja projektu zgodna z camera_demo.py
DATA_DIR = './archive/DATASET/test'
MODEL_PATH = 'resnet18_rafdb.pth'
OUTPUT_DIR = 'wykresy'
PLOT_PATH = os.path.join(OUTPUT_DIR, 'benchmark_fps.png')
TEX_PATH = os.path.join(OUTPUT_DIR, 'benchmark_table.tex')

FRAME_SIZE = (640, 480)
WARMUP_RUNS = 20
TIMED_RUNS = 100
COOLDOWN_SECONDS = 3


def configure_academic_style() -> None:
    """Ustawia akademicki styl wykresu w jakości publikacyjnej (300 DPI)."""
    plt.rcParams.update({
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'font.family': 'DejaVu Sans',
        'font.size': 11,
        'axes.titlesize': 13,
        'axes.titleweight': 'bold',
        'axes.labelsize': 11,
        'xtick.labelsize': 10.5,
        'ytick.labelsize': 10,
        'legend.fontsize': 10,
        'axes.edgecolor': '#333333',
        'axes.linewidth': 0.8,
    })


def build_classifier(model_path: str, device: torch.device) -> tuple[nn.Module, transforms.Compose]:
    """Inicjalizuje ResNet-18 i transformację wejściową zgodnie z camera_demo.py."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f'Brak pliku wag modelu: {model_path}')

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 7)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model = model.to(device).eval()

    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return model, preprocess


def _has_valid_detection(mtcnn: MTCNN, frame: Image.Image) -> bool:
    boxes, probs, _ = mtcnn.detect(frame, landmarks=True)
    if boxes is None or len(boxes) == 0 or probs[0] is None or float(probs[0]) <= 0.90:
        return False
    x1, y1, x2, y2 = [max(0, int(b)) for b in boxes[0]]
    x2 = min(frame.width, x2)
    y2 = min(frame.height, y2)
    return x2 > x1 and y2 > y1


def _place_centered_on_canvas(face_img: Image.Image, canvas_size: tuple[int, int] = FRAME_SIZE) -> Image.Image:
    canvas = Image.new('RGB', canvas_size, color=(128, 128, 128))
    face_resized = face_img.resize((240, 240), Image.BILINEAR)
    offset_x = (canvas_size[0] - 240) // 2
    offset_y = (canvas_size[1] - 240) // 2
    canvas.paste(face_resized, (offset_x, offset_y))
    return canvas


def prepare_test_frame(image_path: str | None = None) -> tuple[Image.Image, str]:
    """Przygotowuje rzeczywistą klatkę 640x480 RGB z twarzą wykrywaną przez MTCNN."""
    verify_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    mtcnn = MTCNN(keep_all=False, device=verify_device)

    if image_path is not None:
        if not os.path.exists(image_path):
            raise FileNotFoundError(f'Nie znaleziono pliku: {image_path}')
        raw_img = Image.open(image_path).convert('RGB')
        resized = raw_img.resize(FRAME_SIZE, Image.BILINEAR)
        if _has_valid_detection(mtcnn, resized):
            return resized, image_path
        centered = _place_centered_on_canvas(raw_img)
        if _has_valid_detection(mtcnn, centered):
            return centered, image_path
        raise RuntimeError(f'MTCNN nie wykrył twarzy (prob > 0.90) na obrazie: {image_path}')

    if not os.path.isdir(DATA_DIR):
        raise FileNotFoundError(f'Brak katalogu testowego RAF-DB: {DATA_DIR}')

    # Priorytetowo przeszukujemy folder klasy '4' (Szczęście), następnie pozostałe klasy
    preferred_order = ['4', '1', '2', '3', '5', '6', '7']
    existing_dirs = [d for d in preferred_order if os.path.isdir(os.path.join(DATA_DIR, d))]
    for d in sorted(os.listdir(DATA_DIR)):
        if os.path.isdir(os.path.join(DATA_DIR, d)) and d not in existing_dirs:
            existing_dirs.append(d)

    for cls_dir in existing_dirs:
        folder = os.path.join(DATA_DIR, cls_dir)
        for fname in sorted(os.listdir(folder)):
            if not fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue
            fpath = os.path.join(folder, fname)
            pil_img = Image.open(fpath).convert('RGB')
            frame = _place_centered_on_canvas(pil_img)
            if _has_valid_detection(mtcnn, frame):
                return frame, fpath

    raise RuntimeError(f'Nie znaleziono zdjęcia w {DATA_DIR}, dla którego MTCNN wykrywa twarz.')


def benchmark_pipeline(
    mtcnn_device: torch.device,
    resnet_device: torch.device,
    label: str,
    model_path: str,
    frame: Image.Image,
    warmup_runs: int = WARMUP_RUNS,
    timed_runs: int = TIMED_RUNS,
) -> dict[str, float | str]:
    """Mierzy czas Etapu 1 (MTCNN) i Etapu 2 (ResNet-18) dla zadanej pary urządzeń."""

    def sync(dev: torch.device) -> None:
        if dev.type == 'cuda':
            torch.cuda.synchronize(dev)

    mtcnn = MTCNN(keep_all=False, device=mtcnn_device)
    model, preprocess = build_classifier(model_path, resnet_device)

    width, height = frame.size
    stage1_times_ms: list[float] = []
    stage2_times_ms: list[float] = []
    total_times_ms: list[float] = []

    with torch.no_grad():
        # Faza rozgrzewki (warm-up)
        for _ in range(warmup_runs):
            boxes, probs, landmarks = mtcnn.detect(frame, landmarks=True)
            if boxes is None or len(boxes) == 0 or probs[0] is None:
                raise RuntimeError(f'MTCNN utracił detekcję podczas rozgrzewki ({label}).')
            x1, y1, x2, y2 = [max(0, int(b)) for b in boxes[0]]
            x2 = min(width, x2)
            y2 = min(height, y2)
            face_crop = frame.crop((x1, y1, x2, y2))

            input_tensor = preprocess(face_crop).unsqueeze(0).to(resnet_device)
            outputs = model(input_tensor)
            probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
            _, _ = torch.max(probabilities, 0)
        sync(mtcnn_device)
        sync(resnet_device)

        # Właściwy pomiar 100 iteracji
        for _ in range(timed_runs):
            # Etap 1: Detekcja i wycięcie twarzy przez MTCNN
            sync(mtcnn_device)
            t0 = time.perf_counter()
            boxes, probs, landmarks = mtcnn.detect(frame, landmarks=True)
            if boxes is None or len(boxes) == 0 or probs[0] is None:
                raise RuntimeError(f'MTCNN nie wykrył twarzy podczas pomiaru ({label}).')
            x1, y1, x2, y2 = [max(0, int(b)) for b in boxes[0]]
            x2 = min(width, x2)
            y2 = min(height, y2)
            face_crop = frame.crop((x1, y1, x2, y2))
            sync(mtcnn_device)
            t1 = time.perf_counter()

            # Etap 2: Przygotowanie tensora + inferencja ResNet-18 + Softmax
            sync(resnet_device)
            t2 = time.perf_counter()
            input_tensor = preprocess(face_crop).unsqueeze(0).to(resnet_device)
            outputs = model(input_tensor)
            probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
            _, _ = torch.max(probabilities, 0)
            sync(resnet_device)
            t3 = time.perf_counter()

            s1_ms = (t1 - t0) * 1000.0
            s2_ms = (t3 - t2) * 1000.0
            stage1_times_ms.append(s1_ms)
            stage2_times_ms.append(s2_ms)
            total_times_ms.append(s1_ms + s2_ms)

    mtcnn_mean = float(np.mean(stage1_times_ms))
    mtcnn_std = float(np.std(stage1_times_ms))
    resnet_mean = float(np.mean(stage2_times_ms))
    resnet_std = float(np.std(stage2_times_ms))
    total_mean = float(np.mean(total_times_ms))
    total_std = float(np.std(total_times_ms))
    fps = 1000.0 / total_mean

    return {
        'label': label,
        'mtcnn_device': str(mtcnn_device),
        'resnet_device': str(resnet_device),
        'mtcnn_mean': mtcnn_mean,
        'mtcnn_std': mtcnn_std,
        'resnet_mean': resnet_mean,
        'resnet_std': resnet_std,
        'total_mean': total_mean,
        'total_std': total_std,
        'fps': fps,
    }


def print_results_table(results: list[dict[str, float | str]], sample_path: str) -> None:
    """Wypisuje przejrzystą tabelę wyników w konsoli oraz wskazuje najszybszy wariant."""
    print('\n' + '=' * 99)
    print(f'BENCHMARK WYDAJNOŚCI SYSTEMU FER (klatka {FRAME_SIZE[0]}x{FRAME_SIZE[1]} RGB)')
    print(f'Próbka: {sample_path} | Warm-up: {WARMUP_RUNS} | Iteracje pomiarowe: {TIMED_RUNS}')
    print('=' * 99)
    header = (
        f"{'Urządzenie':<38} | {'MTCNN [ms]':<16} | {'ResNet-18 [ms]':<16} | "
        f"{'Razem [ms]':<17} | {'FPS':>7}"
    )
    print(header)
    print('-' * 99)

    for r in results:
        mtcnn_str = f"{r['mtcnn_mean']:6.2f} +/- {r['mtcnn_std']:4.2f}"
        resnet_str = f"{r['resnet_mean']:6.2f} +/- {r['resnet_std']:4.2f}"
        total_str = f"{r['total_mean']:6.2f} +/- {r['total_std']:4.2f}"
        print(
            f"{str(r['label']):<38} | {mtcnn_str:<16} | {resnet_str:<16} | "
            f"{total_str:<17} | {float(r['fps']):7.2f}"
        )

    print('=' * 99)
    best = min(results, key=lambda item: float(item['total_mean']))
    cpu_total = float(results[0]['total_mean'])
    speedup_vs_cpu = cpu_total / float(best['total_mean'])
    print(
        f"Najszybsza konfiguracja: {best['label']} "
        f"({float(best['total_mean']):.2f} ms, {float(best['fps']):.2f} FPS | "
        f"{speedup_vs_cpu:.2f}x szybciej od CPU)"
    )
    if len(results) >= 3 and best is results[2]:
        gpu_total = float(results[1]['total_mean'])
        speedup_vs_gpu = gpu_total / float(best['total_mean'])
        print(f'Przyspieszenie trybu hybrydowego względem pełnego GPU: {speedup_vs_gpu:.2f}x')
    print('=' * 99)


def plot_benchmark_chart(results: list[dict[str, float | str]], output_path: str) -> None:
    """Generuje skumulowany wykres słupkowy czasu przetwarzania i FPS (300 DPI)."""
    configure_academic_style()

    labels = [str(r['label']).replace(' (', '\n(') for r in results]
    mtcnn_vals = np.array([float(r['mtcnn_mean']) for r in results])
    resnet_vals = np.array([float(r['resnet_mean']) for r in results])
    totals = np.array([float(r['total_mean']) for r in results])
    fps_vals = np.array([float(r['fps']) for r in results])

    x = np.arange(len(results))
    width = 0.44
    max_total = float(totals.max())

    fig, ax = plt.subplots(figsize=(10.4, 6.0))

    ax.bar(
        x,
        mtcnn_vals,
        width,
        label='Etap 1: MTCNN (detekcja i wycięcie twarzy)',
        color='#2b5c8f',
        edgecolor='#1a365d',
        linewidth=0.8,
        zorder=3,
    )
    ax.bar(
        x,
        resnet_vals,
        width,
        bottom=mtcnn_vals,
        label='Etap 2: ResNet-18 (tensor + inferencja)',
        color='#d97724',
        edgecolor='#8c460c',
        linewidth=0.8,
        zorder=3,
    )

    ax.set_ylim(0, max_total * 1.28)
    ax.grid(axis='y', linestyle='--', alpha=0.45, zorder=0)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    for i in range(len(results)):
        m_val = mtcnn_vals[i]
        r_val = resnet_vals[i]
        t_val = totals[i]
        fps = fps_vals[i]

        # Etykieta Etapu 1 wewnątrz dolnego słupka
        if m_val >= max_total * 0.08:
            ax.text(
                x[i],
                m_val / 2.0,
                f'{m_val:.1f} ms',
                ha='center',
                va='center',
                color='white',
                fontsize=9.5,
                fontweight='semibold',
                zorder=5,
            )

        # Etykieta Etapu 2 (wewnątrz słupka jeśli wystarczająco wysoki, lub z boku z linią pomocniczą)
        if r_val >= max_total * 0.095:
            ax.text(
                x[i],
                m_val + r_val / 2.0,
                f'{r_val:.1f} ms',
                ha='center',
                va='center',
                color='white',
                fontsize=9.5,
                fontweight='semibold',
                zorder=5,
            )
        else:
            ax.annotate(
                f'{r_val:.1f} ms',
                xy=(x[i] + width / 2.0, m_val + r_val / 2.0),
                xytext=(x[i] + width / 2.0 + 0.08, m_val + r_val * 0.5 + max_total * 0.02),
                ha='left',
                va='center',
                fontsize=9.0,
                fontweight='semibold',
                color='#8c460c',
                arrowprops=dict(arrowstyle='-', color='#8c460c', lw=0.9),
                zorder=5,
            )

        # Łączny czas i FPS nad słupkiem
        ax.text(
            x[i],
            t_val + max_total * 0.03,
            f'{t_val:.1f} ms\n({fps:.1f} FPS)',
            ha='center',
            va='bottom',
            fontsize=10.5,
            fontweight='bold',
            color='#111111',
            zorder=5,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlim(-0.55, len(results) - 0.30)
    ax.set_ylabel('Średni czas przetwarzania klatki [ms]')
    ax.set_title(
        f'Porównanie czasu przetwarzania pojedynczej klatki ({FRAME_SIZE[0]}×{FRAME_SIZE[1]} RGB)\n'
        f'CPU vs GPU vs tryb hybrydowy (średnia ze {TIMED_RUNS} iteracji po {WARMUP_RUNS} rozgrzewkowych)',
        pad=14,
    )
    ax.legend(frameon=True, facecolor='white', edgecolor='#cccccc', loc='upper right')

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)


def save_latex_table(results: list[dict[str, float | str]], tex_path: str) -> None:
    """Eksportuje wyniki wydajnościowe do gotowej tabeli LaTeX (środowisko tabular)."""
    lines = [
        r'\begin{table}[htbp]',
        r'\centering',
        (
            f'\\caption{{Porównanie czasu przetwarzania pojedynczej klatki wideo '
            f'({FRAME_SIZE[0]}$\\times${FRAME_SIZE[1]} RGB) oraz przepustowości FPS dla trybu CPU, GPU i hybrydowego '
            f'(średnia $\\pm$ odchylenie standardowe ze {TIMED_RUNS} iteracji po {WARMUP_RUNS} przebiegach rozgrzewkowych).}}'
        ),
        r'\label{tab:benchmark_fps}',
        r'\begin{tabular}{|l|c|c|c|c|}',
        r'\hline',
        r'\textbf{Urządzenie} & \textbf{MTCNN [ms]} & \textbf{ResNet-18 [ms]} & \textbf{Razem [ms]} & \textbf{FPS} \\',
        r'\hline',
    ]

    for r in results:
        lines.append(
            f"{r['label']} & "
            f"{r['mtcnn_mean']:.2f} $\\pm$ {r['mtcnn_std']:.2f} & "
            f"{r['resnet_mean']:.2f} $\\pm$ {r['resnet_std']:.2f} & "
            f"{r['total_mean']:.2f} $\\pm$ {r['total_std']:.2f} & "
            f"{r['fps']:.2f} \\\\"
        )
        lines.append(r'\hline')

    lines.extend([
        r'\end{tabular}',
        r'\end{table}',
        '',
    ])

    with open(tex_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Benchmark FPS i latencji potoku MTCNN + ResNet-18 dla CPU, GPU oraz trybu hybrydowego.'
    )
    parser.add_argument(
        '--image',
        type=str,
        default=None,
        help='Opcjonalna ścieżka do własnego zdjęcia testowego z dysku.',
    )
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    frame, sample_path = prepare_test_frame(args.image)

    def cooldown(next_label: str) -> None:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f'Pauza {COOLDOWN_SECONDS}s przed benchmarkiem: {next_label}...')
        time.sleep(COOLDOWN_SECONDS)

    results: list[dict[str, float | str]] = []
    cooldown('CPU')
    results.append(
        benchmark_pipeline(
            mtcnn_device=torch.device('cpu'),
            resnet_device=torch.device('cpu'),
            label='CPU',
            model_path=MODEL_PATH,
            frame=frame,
        )
    )

    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_label = f'GPU ({gpu_name})'
        cooldown(gpu_label)
        results.append(
            benchmark_pipeline(
                mtcnn_device=torch.device('cuda'),
                resnet_device=torch.device('cuda'),
                label=gpu_label,
                model_path=MODEL_PATH,
                frame=frame,
            )
        )
        hybrid_label = 'Hybrydowy (MTCNN: CPU, ResNet: GPU)'
        cooldown(hybrid_label)
        results.append(
            benchmark_pipeline(
                mtcnn_device=torch.device('cpu'),
                resnet_device=torch.device('cuda'),
                label=hybrid_label,
                model_path=MODEL_PATH,
                frame=frame,
            )
        )
    else:
        print('Uwaga: CUDA niedostępne — pominięto tryb GPU i hybrydowy.')

    print_results_table(results, sample_path)
    plot_benchmark_chart(results, PLOT_PATH)
    save_latex_table(results, TEX_PATH)

    print(f'[OK] Zapisano wykres: {PLOT_PATH}')
    print(f'[OK] Zapisano tabelę LaTeX: {TEX_PATH}')


if __name__ == '__main__':
    main()
