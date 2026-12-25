"""Przy kilku twarzach w kadrze do próby wybierana jest twarz o największej powierzchni ramki spośród detekcji z pewnością powyżej 0,90."""

from __future__ import annotations

import argparse
import csv
import os
import random
import time

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
from PIL import Image
from sklearn.metrics import confusion_matrix
import torch
import torch.nn as nn
from torchvision import models, transforms
from facenet_pytorch import MTCNN

from camera_demo import DEFAULT_MODE, EMOCJE, MODEL_PATH, resolve_devices


CLASS_NAMES_PL = [
    'Zaskoczenie',
    'Strach',
    'Obrzydzenie',
    'Szczęście',
    'Smutek',
    'Złość',
    'Neutralny',
]


def build_classifier(model_path: str, device: torch.device) -> tuple[nn.Module, transforms.Compose]:
    """Inicjalizuje ResNet-18 i potok wstępnego przetwarzania identyczny jak w camera_demo.py."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f'Brak pliku wag modelu: {model_path}')

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES_PL))
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model = model.to(device).eval()

    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return model, preprocess


def select_largest_valid_face(
    boxes: np.ndarray | None,
    probs: np.ndarray | None,
    landmarks: np.ndarray | None,
    width: int,
    height: int,
    prob_threshold: float = 0.90,
) -> tuple[tuple[int, int, int, int], float, np.ndarray] | None:
    """Wybiera twarz o największej powierzchni ramki (w granicach kadru) przy pewności > 0,90."""
    if boxes is None or probs is None or landmarks is None:
        return None

    best_face: tuple[tuple[int, int, int, int], float, np.ndarray] | None = None
    best_area = 0

    for box, prob, lm in zip(boxes, probs, landmarks):
        if prob is None or float(prob) <= prob_threshold:
            continue
        x1 = max(0, int(box[0]))
        y1 = max(0, int(box[1]))
        x2 = min(width, int(box[2]))
        y2 = min(height, int(box[3]))
        if x2 <= x1 or y2 <= y1:
            continue
        area = (x2 - x1) * (y2 - y1)
        if area > best_area:
            best_area = area
            best_face = ((x1, y1, x2, y2), float(prob), lm)

    return best_face


def save_results_and_plot(
    records: list[tuple[int, int, float]],
    csv_path: str,
    plot_path: str,
) -> None:
    """Zapisuje zebrane próby do CSV, wypisuje metryki w konsoli i generuje macierz pomyłek PNG."""
    if not records:
        print('Brak zapisanych prób — nie utworzono pliku CSV ani wykresu.')
        return

    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['emocja_docelowa', 'emocja_przewidziana', 'pewnosc'])
        for target_idx, pred_idx, conf in records:
            writer.writerow([CLASS_NAMES_PL[target_idx], CLASS_NAMES_PL[pred_idx], f'{conf:.4f}'])

    y_true = np.array([r[0] for r in records], dtype=int)
    y_pred = np.array([r[1] for r in records], dtype=int)

    num_classes = len(CLASS_NAMES_PL)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    row_sums = cm.sum(axis=1)
    cm_norm = np.zeros_like(cm, dtype=np.float64)
    for i in range(num_classes):
        if row_sums[i] > 0:
            cm_norm[i] = cm[i].astype(np.float64) / row_sums[i]

    overall_acc = float((y_true == y_pred).mean() * 100.0)

    print('\n' + '=' * 68)
    print(f'PODSUMOWANIE TESTU NA ŻYWO (liczba prób: {len(records)})')
    print(f'Overall Accuracy: {overall_acc:.2f}%')
    print('-' * 68)
    print(f"{'Klasa emocji':<15} | {'Próby':>6} | {'Poprawne':>8} | {'Trafność':>10}")
    print('-' * 68)
    for i, name in enumerate(CLASS_NAMES_PL):
        support = int(row_sums[i])
        correct = int(cm[i, i])
        acc_str = f'{cm_norm[i, i] * 100.0:.1f}%' if support > 0 else 'brak prób'
        print(f'{name:<15} | {support:>6} | {correct:>8} | {acc_str:>10}')
    print('=' * 68)
    print('Macierz pomyłek (wiersze = docelowa, kolumny = przewidziana):')
    print(cm)
    print('=' * 68)

    plt.rcParams.update({
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'font.family': 'DejaVu Sans',
        'font.size': 10.5,
    })

    fig, ax = plt.subplots(figsize=(9.2, 7.6))
    im = ax.imshow(cm_norm, interpolation='nearest', cmap='Blues', vmin=0.0, vmax=1.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.yaxis.set_major_formatter(FuncFormatter(lambda val, _: f'{val * 100:.0f}%'))
    cbar.set_label('Odsetek predykcji w klasie docelowej', rotation=270, labelpad=18)

    y_labels = [
        f'{name} ({cm_norm[i, i] * 100:.0f}%)' if row_sums[i] > 0 else f'{name} (n/d)'
        for i, name in enumerate(CLASS_NAMES_PL)
    ]
    ax.set_xticks(np.arange(num_classes))
    ax.set_yticks(np.arange(num_classes))
    ax.set_xticklabels(CLASS_NAMES_PL, rotation=30, ha='right')
    ax.set_yticklabels(y_labels)

    for i in range(num_classes):
        for j in range(num_classes):
            if row_sums[i] == 0:
                cell_text = '—'
                text_color = '#555555'
            else:
                val = cm_norm[i, j]
                cell_text = f'{val * 100:.1f}%\n({int(cm[i, j])}/{int(row_sums[i])})'
                text_color = 'white' if val > 0.50 else '#111111'
            ax.text(
                j,
                i,
                cell_text,
                ha='center',
                va='center',
                color=text_color,
                fontsize=8.5,
                fontweight='semibold' if i == j else 'normal',
            )

    ax.set_title(
        f'Macierz pomyłek – test jakościowy na żywo (N = {len(records)})\n'
        f'Overall Accuracy: {overall_acc:.2f}%',
        fontsize=12.5,
        fontweight='bold',
        pad=14,
    )
    ax.set_xlabel('Emocja przewidziana')
    ax.set_ylabel('Emocja docelowa (trafność klasy)')

    fig.tight_layout()
    fig.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

    print(f'[OK] Zapisano wyniki CSV: {csv_path}')
    print(f'[OK] Zapisano macierz pomyłek: {plot_path}')


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Protokół testów jakościowych na żywo (kamera) dla MTCNN + ResNet-18.'
    )
    parser.add_argument(
        '--mode',
        choices=['hybrid', 'gpu', 'cpu'],
        default=DEFAULT_MODE,
        help=f"Tryb przydziału urządzeń (domyślny: '{DEFAULT_MODE}').",
    )
    parser.add_argument(
        '--trials-per-class',
        type=int,
        default=20,
        help='Liczba powtórzeń na każdą z 7 emocji (domyślnie: 20).',
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=None,
        help='Opcjonalne ziarno losowości kolejności prób.',
    )
    parser.add_argument('--camera', type=int, default=0, help='Indeks kamery OpenCV (domyślnie: 0).')
    parser.add_argument('--csv', type=str, default='live_test_results.csv', help='Ścieżka wyjściowa pliku CSV.')
    parser.add_argument('--plot', type=str, default='live_test_confusion.png', help='Ścieżka wyjściowa macierzy PNG.')
    args = parser.parse_args()

    if args.trials_per_class <= 0:
        raise ValueError('Parametr --trials-per-class musi być większy od 0.')

    mtcnn_device, classifier_device = resolve_devices(args.mode)
    print(
        f'Uruchamianie testu na żywo | Tryb: {args.mode} | '
        f'MTCNN: {mtcnn_device} | ResNet-18: {classifier_device}'
    )

    mtcnn = MTCNN(keep_all=False, device=mtcnn_device)
    model, preprocess = build_classifier(MODEL_PATH, classifier_device)

    rng = random.Random(args.seed)
    trial_queue = [cls_idx for cls_idx in range(len(CLASS_NAMES_PL)) for _ in range(args.trials_per_class)]
    rng.shuffle(trial_queue)
    total_trials = len(trial_queue)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f'Nie udało się otworzyć kamery o indeksie {args.camera}.')

    records: list[tuple[int, int, float]] = []
    trial_idx = 0
    status_msg = 'Ustaw twarz w kadrze i nacisnij SPACJE'
    status_color = (220, 220, 220)
    status_until = 0.0

    try:
        while trial_idx < total_trials:
            ret, frame = cap.read()
            if not ret:
                print('Przerwano odczyt klatki z kamery.')
                break

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb_frame)
            boxes, probs, landmarks = mtcnn.detect(pil_img, landmarks=True)
            detected = select_largest_valid_face(boxes, probs, landmarks, pil_img.width, pil_img.height)

            if detected is not None:
                (x1, y1, x2, y2), det_prob, lm = detected
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 0), 2)
                for point in lm:
                    cv2.circle(frame, (int(point[0]), int(point[1])), 3, (0, 0, 255), -1)
                face_status = f'Twarz wykryta ({det_prob * 100:.0f}%)'
                face_color = (0, 255, 0)
            else:
                face_status = 'Brak twarzy w kadrze'
                face_color = (0, 120, 255)

            target_idx = trial_queue[trial_idx]
            target_label = EMOCJE[target_idx]

            # Pasek instrukcji u góry okna (czytelny kontrast na ciemnym tle)
            cv2.rectangle(frame, (0, 0), (frame.shape[1], 115), (20, 20, 20), -1)
            cv2.putText(
                frame,
                f'Proba {trial_idx + 1}/{total_trials} | Odegraj: {target_label}',
                (12, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.72,
                (0, 255, 255),
                2,
            )
            cv2.putText(
                frame,
                f'SPACJA = zapisz predykcje | q = przerwij i zapisz | {face_status}',
                (12, 62),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                face_color,
                1,
            )

            now = time.monotonic()
            active_msg = status_msg if now <= status_until else 'Gotowy: ustaw mimike i nacisnij SPACJE'
            active_color = status_color if now <= status_until else (210, 210, 210)
            cv2.putText(frame, active_msg, (12, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.56, active_color, 1)

            cv2.imshow('Test jakosciowy na zywo - FER', frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q') or key == ord('Q'):
                print(f'\nPrzerwano przez użytkownika po {len(records)} zapisanych próbach.')
                break

            if key == 32:  # SPACJA
                if detected is None:
                    status_msg = 'Brak twarzy w kadrze - proba pominieta, sprobuj ponownie'
                    status_color = (0, 80, 255)
                    status_until = time.monotonic() + 2.0
                    print(f'[POMINIĘTO] Próba {trial_idx + 1}/{total_trials}: brak twarzy w kadrze.')
                    continue

                (x1, y1, x2, y2), _, _ = detected
                face_crop = pil_img.crop((x1, y1, x2, y2))
                input_tensor = preprocess(face_crop).unsqueeze(0).to(classifier_device)
                with torch.no_grad():
                    outputs = model(input_tensor)
                    probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
                    conf, pred_tensor = torch.max(probabilities, 0)

                pred_idx = int(pred_tensor.item())
                conf_val = float(conf.item())
                records.append((target_idx, pred_idx, conf_val))

                print(
                    f'[{trial_idx + 1}/{total_trials}] Cel: {CLASS_NAMES_PL[target_idx]:<12} | '
                    f'Predykcja: {CLASS_NAMES_PL[pred_idx]:<12} ({conf_val * 100:.1f}%)'
                )

                status_msg = f'Zapisano: {EMOCJE[pred_idx]} ({conf_val * 100:.1f}%)'
                status_color = (0, 255, 120) if pred_idx == target_idx else (0, 200, 255)
                status_until = time.monotonic() + 1.5
                trial_idx += 1
    finally:
        cap.release()
        cv2.destroyAllWindows()

    save_results_and_plot(records, args.csv, args.plot)


if __name__ == '__main__':
    main()
