import json
import os
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms


DATA_DIR = './archive/DATASET'
MODEL_PATH = 'resnet18_rafdb.pth'
HISTORY_PATH = 'training_history.json'
CURVES_PATH = 'learning_curves.png'

EPOCHS = 15       # Dostosuj liczbę epok w razie potrzeby
BATCH_SIZE = 32   # Przy włączonym AMP (FP16) na GTX 1650 Ti (4 GB VRAM) bezpiecznie działa także 64
LEARNING_RATE = 0.0001


def plot_learning_curves(history: dict, output_path: str = CURVES_PATH) -> None:
    """Generuje 2-panelowy wykres funkcji straty i dokładności w jakości publikacyjnej (300 DPI)."""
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
        history['val_loss'],
        label='Strata walidacyjna (Val Loss)',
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
        history['val_acc'],
        label='Dokładność walidacyjna (Val Acc)',
        color='#2ca02c',
        linewidth=2.0,
        linestyle='--',
        marker=marker_style,
    )
    ax_acc.set_title('Przebieg dokładności klasyfikacji')
    ax_acc.set_xlabel('Epoka')
    ax_acc.set_ylabel('Dokładność [%]')
    ax_acc.set_xticks(epochs_range)
    ax_acc.grid(True, linestyle='--', alpha=0.45)
    ax_acc.spines['top'].set_visible(False)
    ax_acc.spines['right'].set_visible(False)
    ax_acc.legend(frameon=True, facecolor='white', edgecolor='#cccccc', loc='lower right')

    fig.suptitle('Krzywe uczenia modelu ResNet-18 na zbiorze RAF-DB', fontsize=14, fontweight='bold', y=1.02)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)


def main() -> None:
    use_cuda = torch.cuda.is_available()
    device = torch.device('cuda' if use_cuda else 'cpu')
    print(f'Urządzenie obliczeniowe: {device}')

    if use_cuda:
        torch.backends.cudnn.benchmark = True
        print(f'Karta GPU: {torch.cuda.get_device_name(0)} | AMP (FP16): WŁĄCZONE')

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

    num_workers = min(4, os.cpu_count() or 1)
    use_persistent = num_workers > 0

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
    print(f'DataLoader: batch_size={BATCH_SIZE}, num_workers={num_workers}, pin_memory={use_cuda}')

    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 7)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scaler = torch.amp.GradScaler('cuda', enabled=use_cuda)

    history = {
        'train_loss': [],
        'val_loss': [],
        'train_acc': [],
        'val_acc': [],
    }
    best_val_acc = -1.0

    print(f'Rozpoczynam trening ({EPOCHS} epok)...')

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

            with torch.amp.autocast('cuda', enabled=use_cuda):
                outputs = model(inputs)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            batch_size = labels.size(0)
            loss_val = loss.item()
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

        # --- Faza walidacji ---
        model.eval()
        val_loss_sum = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs = inputs.to(device, non_blocking=use_cuda)
                labels = labels.to(device, non_blocking=use_cuda)

                with torch.amp.autocast('cuda', enabled=use_cuda):
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)

                batch_size = labels.size(0)
                val_loss_sum += loss.item() * batch_size
                _, predicted = outputs.max(1)
                val_total += batch_size
                val_correct += predicted.eq(labels).sum().item()

        epoch_val_loss = val_loss_sum / val_total
        epoch_val_acc = 100.0 * val_correct / val_total
        elapsed = time.perf_counter() - epoch_start

        history['train_loss'].append(round(epoch_train_loss, 6))
        history['val_loss'].append(round(epoch_val_loss, 6))
        history['train_acc'].append(round(epoch_train_acc, 4))
        history['val_acc'].append(round(epoch_val_acc, 4))

        with open(HISTORY_PATH, 'w', encoding='utf-8') as f:
            json.dump(history, f, indent=2, ensure_ascii=False)

        print(
            f'\n==> Koniec epoki [{epoch + 1}/{EPOCHS}] ({elapsed:.1f}s) | '
            f'Train Loss: {epoch_train_loss:.4f}, Train Acc: {epoch_train_acc:.2f}% | '
            f'Val Loss: {epoch_val_loss:.4f}, Val Acc: {epoch_val_acc:.2f}%'
        )

        if epoch_val_acc > best_val_acc:
            best_val_acc = epoch_val_acc
            torch.save(model.state_dict(), MODEL_PATH)
            print(f'    [*] Zapisano nowy najlepszy model -> {MODEL_PATH} (Val Acc: {best_val_acc:.2f}%)')

    plot_learning_curves(history, CURVES_PATH)
    print(f'\nZapisano historię treningu do {HISTORY_PATH} oraz krzywe uczenia do {CURVES_PATH}.')


if __name__ == '__main__':
    main()
