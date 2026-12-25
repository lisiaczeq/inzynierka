from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import math
import os
import platform
import random
import sys
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
from torchvision import datasets, models, transforms


SCRIPT_VERSION = 'retrain-fp32-v1.0'
DATA_DIR = './archive/DATASET'
MODEL_PATH = 'resnet18_rafdb.pth'
HISTORY_PATH = 'training_history.json'
CURVES_PATH = 'learning_curves.png'

EPOCHS = 15
BATCH_SIZE = 32
LEARNING_RATE = 0.0001
SEED = 42


def set_seed(seed: int, use_cuda: bool) -> None:
    """Ustawia stałe ziarno losowości dla Pythona, NumPy i PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if use_cuda:
        torch.cuda.manual_seed_all(seed)


def save_history(history: dict, output_path: str = HISTORY_PATH) -> None:
    """Zapisuje historię metryk treningowych i testowych do pliku JSON."""
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(history, f, indent=2, ensure_ascii=False)


def abort_non_finite(message: str, history: dict) -> None:
    """Zapisuje dotychczasową historię i przerywa trening bez zapisywania uszkodzonego checkpointu."""
    print(f'\n[BŁĄD NUMERYCZNY] {message}')
    save_history(history, HISTORY_PATH)
    print(f'Zapisano bezpieczną historię do {HISTORY_PATH}. Checkpoint nie został nadpisany.')
    sys.exit(1)


def plot_learning_curves(history: dict, output_path: str = CURVES_PATH) -> None:
    """Generuje 2-panelowy wykres funkcji straty i dokładności (Train vs Test) w 300 DPI."""
    epochs_range = list(range(1, len(history['train_loss']) + 1))

    plt.rcParams.update({
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'font.family': 'DejaVu Sans',
        'font.size': 11,
        'axes.titlesize': 13,
        'axes.titleweight': 'bold',
        'axes.labelsize': 11,
    })

    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    marker_style = 'o' if len(epochs_range) <= 20 else None

    # Panel 1: Funkcja straty
    ax_loss.plot(
        epochs_range,
        history['train_loss'],
        label='Strata treningowa (Train Loss)',
        color='#1f77b4',
        linewidth=2.0,
        marker=marker_style,
    )
    ax_loss.plot(
        epochs_range,
        history['test_loss'],
        label='Strata testowa (Test Loss)',
        color='#d62728',
        linewidth=2.0,
        linestyle='--',
        marker=marker_style,
    )
    ax_loss.set_title('Przebieg funkcji straty (Cross-Entropy)')
    ax_loss.set_xlabel('Epoka')
    ax_loss.set_ylabel('Wartość straty (Loss)')
    ax_loss.set_xticks(epochs_range)
    ax_loss.grid(True, linestyle='--', alpha=0.45)
    ax_loss.spines['top'].set_visible(False)
    ax_loss.spines['right'].set_visible(False)
    ax_loss.legend(frameon=True, facecolor='white', edgecolor='#cccccc')

    # Panel 2: Dokładność (Accuracy)
    ax_acc.plot(
        epochs_range,
        history['train_acc'],
        label='Dokładność treningowa (Train Acc)',
        color='#1f77b4',
        linewidth=2.0,
        marker=marker_style,
    )
    ax_acc.plot(
        epochs_range,
        history['test_acc'],
        label='Dokładność testowa (Test Acc)',
        color='#2ca02c',
        linewidth=2.0,
        linestyle='--',
        marker=marker_style,
    )
    best_ep = history.get('best_epoch')
    if best_ep is not None and 1 <= best_ep <= len(epochs_range):
        best_acc = history['test_acc'][best_ep - 1]
        ax_acc.axvline(x=best_ep, color='#2ca02c', linestyle=':', alpha=0.65, linewidth=1.2)
        ax_acc.scatter([best_ep], [best_acc], color='#14532d', zorder=5, s=45, label=f'Najlepsza epoka ({best_ep}: {best_acc:.2f}%)')

    ax_acc.set_title('Przebieg dokładności klasyfikacji')
    ax_acc.set_xlabel('Epoka')
    ax_acc.set_ylabel('Dokładność [%]')
    ax_acc.set_xticks(epochs_range)
    ax_acc.grid(True, linestyle='--', alpha=0.45)
    ax_acc.spines['top'].set_visible(False)
    ax_acc.spines['right'].set_visible(False)
    ax_acc.legend(frameon=True, facecolor='white', edgecolor='#cccccc', loc='lower right')

    fig.suptitle('Krzywe uczenia modelu ResNet-18 na zbiorze RAF-DB (FP32)', fontsize=14, fontweight='bold', y=1.02)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Trening modelu bazowego ResNet-18 na zbiorze RAF-DB (domyślnie FP32).'
    )
    parser.add_argument(
        '--amp',
        action='store_true',
        default=False,
        help='Włącza automatyczną mieszaną precyzję (AMP FP16) na CUDA (domyślnie wyłączone — FP32).',
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=SEED,
        help=f'Ziarno losowości (domyślnie: {SEED}).',
    )
    args = parser.parse_args()

    use_cuda = torch.cuda.is_available()
    device = torch.device('cuda' if use_cuda else 'cpu')

    if args.amp and not use_cuda:
        print('Uwaga: podano flagę --amp, ale CUDA jest niedostępne — kontynuuję w FP32 na CPU.')
    use_amp = bool(args.amp and use_cuda)
    precision_label = 'AMP (FP16)' if use_amp else 'FP32 (pełna precyzja)'

    set_seed(args.seed, use_cuda)

    if use_cuda:
        torch.backends.cudnn.benchmark = True

    num_workers = min(4, os.cpu_count() or 1)
    use_persistent = num_workers > 0

    print('=' * 76)
    print(f'KONFIGURACJA TRENINGU ({SCRIPT_VERSION})')
    print(f'Python:             {platform.python_version()}')
    print(f'PyTorch / TorchVis: {torch.__version__} / {torchvision.__version__}')
    print(f'Urządzenie:         {device}' + (f' ({torch.cuda.get_device_name(0)})' if use_cuda else ''))
    print(f'Precyzja:           {precision_label} (--amp={args.amp})')
    print(f'Ziarno (seed):      {args.seed}')
    print(f'Epoki / Batch / LR: {EPOCHS} / {BATCH_SIZE} / {LEARNING_RATE}')
    print(f'DataLoader:         num_workers={num_workers}, pin_memory={use_cuda}, persistent_workers={use_persistent}')
    print(f'cuDNN benchmark:    {torch.backends.cudnn.benchmark if use_cuda else False}')
    print(f'Dane / Checkpoint:  {DATA_DIR} -> {MODEL_PATH}')
    print('=' * 76)

    transform_train = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    transform_test = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_dataset = datasets.ImageFolder(root=os.path.join(DATA_DIR, 'train'), transform=transform_train)
    test_dataset = datasets.ImageFolder(root=os.path.join(DATA_DIR, 'test'), transform=transform_test)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=use_cuda,
        persistent_workers=use_persistent,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_cuda,
        persistent_workers=use_persistent,
    )

    print(f'Zdjęcia treningowe: {len(train_dataset)} | Zdjęcia testowe: {len(test_dataset)}')
    print(f'Wykryte foldery klas: {train_dataset.classes}')

    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 7)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scaler = torch.amp.GradScaler('cuda', enabled=True) if use_amp else None

    history: dict = {
        'config': {
            'script_version': SCRIPT_VERSION,
            'device': str(device),
            'gpu_name': torch.cuda.get_device_name(0) if use_cuda else None,
            'precision': 'AMP_FP16' if use_amp else 'FP32',
            'amp_flag': bool(args.amp),
            'seed': args.seed,
            'torch_version': torch.__version__,
            'torchvision_version': torchvision.__version__,
            'epochs': EPOCHS,
            'batch_size': BATCH_SIZE,
            'learning_rate': LEARNING_RATE,
            'num_workers': num_workers,
            'pin_memory': use_cuda,
            'cudnn_benchmark': bool(torch.backends.cudnn.benchmark) if use_cuda else False,
        },
        'train_loss': [],
        'test_loss': [],
        'train_acc': [],
        'test_acc': [],
        'epoch_time_s': [],
        'best_epoch': None,
        'best_test_acc': None,
    }
    best_test_acc = -1.0

    print(f'Rozpoczynam trening ({EPOCHS} epok, {precision_label})...')

    for epoch in range(EPOCHS):
        epoch_start = time.perf_counter()

        # --- Faza treningu ---
        model.train()
        train_loss_sum = 0.0
        running_loss = 0.0
        train_correct = 0
        train_total = 0

        for i, (inputs, labels) in enumerate(train_loader):
            inputs = inputs.to(device, non_blocking=use_cuda)
            labels = labels.to(device, non_blocking=use_cuda)

            optimizer.zero_grad(set_to_none=True)

            amp_ctx = torch.amp.autocast('cuda', enabled=True) if use_amp else nullcontext()
            with amp_ctx:
                outputs = model(inputs)
                loss = criterion(outputs, labels)

            if not torch.isfinite(loss):
                abort_non_finite(
                    f'Wykryto wartość NaN/Inf w stracie treningowej (epoka {epoch + 1}/{EPOCHS}, '
                    f'krok {i + 1}/{len(train_loader)}, loss={loss.item()}).',
                    history,
                )

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            batch_size = labels.size(0)
            loss_val = float(loss.item())
            train_loss_sum += loss_val * batch_size
            running_loss += loss_val
            _, predicted = outputs.max(1)
            train_total += batch_size
            train_correct += predicted.eq(labels).sum().item()

            if (i + 1) % 50 == 0:
                print(
                    f'Epoka [{epoch + 1}/{EPOCHS}], Krok [{i + 1}/{len(train_loader)}], '
                    f'Loss: {running_loss / 50:.4f}, Train Acc: {100.0 * train_correct / train_total:.2f}%'
                )
                running_loss = 0.0

        epoch_train_loss = train_loss_sum / train_total
        epoch_train_acc = 100.0 * train_correct / train_total

        # --- Faza ewaluacji na zbiorze testowym ---
        model.eval()
        test_loss_sum = 0.0
        test_correct = 0
        test_total = 0

        with torch.no_grad():
            for i, (inputs, labels) in enumerate(test_loader):
                inputs = inputs.to(device, non_blocking=use_cuda)
                labels = labels.to(device, non_blocking=use_cuda)

                amp_ctx = torch.amp.autocast('cuda', enabled=True) if use_amp else nullcontext()
                with amp_ctx:
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)

                if not torch.isfinite(loss) or not torch.isfinite(outputs).all():
                    abort_non_finite(
                        f'Wykryto wartość NaN/Inf podczas ewaluacji na zbiorze testowym '
                        f'(epoka {epoch + 1}/{EPOCHS}, krok {i + 1}/{len(test_loader)}).',
                        history,
                    )

                batch_size = labels.size(0)
                test_loss_sum += float(loss.item()) * batch_size
                _, predicted = outputs.max(1)
                test_total += batch_size
                test_correct += predicted.eq(labels).sum().item()

        epoch_test_loss = test_loss_sum / test_total
        epoch_test_acc = 100.0 * test_correct / test_total
        elapsed = time.perf_counter() - epoch_start

        for metric_name, metric_val in (
            ('epoch_train_loss', epoch_train_loss),
            ('epoch_test_loss', epoch_test_loss),
            ('epoch_train_acc', epoch_train_acc),
            ('epoch_test_acc', epoch_test_acc),
        ):
            if not math.isfinite(metric_val):
                abort_non_finite(
                    f'Nieskończona lub NaN wartość metryki {metric_name}={metric_val} po epoce {epoch + 1}.',
                    history,
                )

        history['train_loss'].append(round(epoch_train_loss, 6))
        history['test_loss'].append(round(epoch_test_loss, 6))
        history['train_acc'].append(round(epoch_train_acc, 4))
        history['test_acc'].append(round(epoch_test_acc, 4))
        history['epoch_time_s'].append(round(elapsed, 2))

        if epoch_test_acc > best_test_acc:
            state_dict = model.state_dict()
            if not all(torch.isfinite(v).all() for v in state_dict.values()):
                abort_non_finite(
                    f'Wykryto wartość NaN/Inf w wagach lub buforach modelu po epoce {epoch + 1}.',
                    history,
                )
            best_test_acc = epoch_test_acc
            history['best_epoch'] = epoch + 1
            history['best_test_acc'] = round(best_test_acc, 4)
            torch.save(state_dict, MODEL_PATH)
            saved_best = True
        else:
            saved_best = False

        save_history(history, HISTORY_PATH)

        print(
            f'\n==> Koniec epoki [{epoch + 1}/{EPOCHS}] ({elapsed:.1f}s) | '
            f'Train Loss: {epoch_train_loss:.4f}, Train Acc: {epoch_train_acc:.2f}% | '
            f'Test Loss: {epoch_test_loss:.4f}, Test Acc: {epoch_test_acc:.2f}%'
        )
        if saved_best:
            print(f'    [*] Zapisano nowy najlepszy model -> {MODEL_PATH} (Test Acc: {best_test_acc:.2f}%)')

    plot_learning_curves(history, CURVES_PATH)
    total_time_s = sum(history['epoch_time_s'])
    print(
        f'\nZakończono trening w {total_time_s:.1f}s ({total_time_s / 60.0:.2f} min). '
        f'Najlepsza epoka: {history["best_epoch"]} (Test Acc: {history["best_test_acc"]:.2f}%).'
    )
    print(f'Zapisano historię treningu do {HISTORY_PATH} oraz krzywe uczenia do {CURVES_PATH}.')


if __name__ == '__main__':
    main()
