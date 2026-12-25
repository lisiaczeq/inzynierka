from __future__ import annotations

import argparse
import os

import cv2
import torch
import torch.nn as nn
from torchvision import models, transforms
from facenet_pytorch import MTCNN
from PIL import Image


# Domyślny tryb wykonania ('hybrid', 'gpu' lub 'cpu'); obecnie ustawiony na 'gpu'
DEFAULT_MODE = 'gpu'
MODEL_PATH = 'resnet18_rafdb.pth'

# Etykiety emocji w RAF-DB
EMOCJE = {
    0: 'Zaskoczenie (Surprise)',
    1: 'Strach (Fear)',
    2: 'Obrzydzenie (Disgust)',
    3: 'Szczęście (Happy)',
    4: 'Smutek (Sad)',
    5: 'Złość (Angry)',
    6: 'Neutralny (Neutral)',
}


def resolve_devices(mode: str) -> tuple[torch.device, torch.device]:
    """Zwraca parę urządzeń (mtcnn_device, classifier_device) dla wybranego trybu."""
    has_cuda = torch.cuda.is_available()
    cuda_or_cpu = torch.device('cuda' if has_cuda else 'cpu')
    cpu_device = torch.device('cpu')

    if mode == 'hybrid':
        return cpu_device, cuda_or_cpu
    if mode == 'gpu':
        return cuda_or_cpu, cuda_or_cpu
    if mode == 'cpu':
        return cpu_device, cpu_device

    raise ValueError(f'Nieznany tryb wykonania: {mode}')


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Demo rozpoznawania emocji na żywo z kamery (MTCNN + ResNet-18).'
    )
    parser.add_argument(
        '--mode',
        choices=['hybrid', 'gpu', 'cpu'],
        default=DEFAULT_MODE,
        help=(
            f"Tryb przydziału urządzeń (domyślny: '{DEFAULT_MODE}'): "
            "'hybrid' (MTCNN: CPU, ResNet-18: GPU), 'gpu' (oba na CUDA), 'cpu' (oba na CPU)."
        ),
    )
    args = parser.parse_args()

    mtcnn_device, classifier_device = resolve_devices(args.mode)
    if args.mode in ('hybrid', 'gpu') and not torch.cuda.is_available():
        print('Uwaga: CUDA niedostępne — używam CPU zamiast GPU.')

    print(
        f'Uruchamianie demo | Tryb: {args.mode} | '
        f'MTCNN: {mtcnn_device} | ResNet-18: {classifier_device}'
    )

    # Inicjalizacja MTCNN
    mtcnn = MTCNN(keep_all=False, device=mtcnn_device)

    # Sprawdzenie istnienia wytrenowanego modelu ResNet-18
    use_classifier = os.path.exists(MODEL_PATH)

    if use_classifier:
        print('Znaleziono plik. Ładowanie ResNet-18...')
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 7)
        model.load_state_dict(
            torch.load(MODEL_PATH, map_location=classifier_device, weights_only=True)
        )
        model = model.to(classifier_device).eval()

        preprocess = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    else:
        print(f"Brak pliku '{MODEL_PATH}'. Uruchamiam tryb samej detekcji MTCNN.")

    # Uruchomienie kamery i główna pętla przetwarzania wideo
    cap = cv2.VideoCapture(0)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # OpenCV zwraca klatkę w formacie BGR; MTCNN oraz torchvision wymagają przestrzeni RGB (PIL)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb_frame)

            # Detekcja ramki i 5 punktów kluczowych (oczy, nos, usta)
            boxes, probs, landmarks = mtcnn.detect(pil_img, landmarks=True)

            if boxes is not None:
                for box, prob, landmark in zip(boxes, probs, landmarks):
                    # Odrzucenie detekcji o niskiej pewności (< 90%) ogranicza fałszywe trafienia
                    if prob is not None and prob > 0.90:
                        # Zabezpieczenie przed ujemnymi współrzędnymi ramki na krawędzi obrazu
                        x1, y1, x2, y2 = [max(0, int(b)) for b in box]

                        # Rysowanie ramki twarzy
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                        # Rysowanie 5 punktów kluczowych
                        for point in landmark:
                            cv2.circle(frame, (int(point[0]), int(point[1])), 3, (0, 0, 255), -1)

                        label_text = f'Twarz ({prob * 100:.0f}%)'

                        # Klasyfikacja wyciętej twarzy
                        if use_classifier:
                            face_crop = pil_img.crop((x1, y1, x2, y2))
                            if face_crop.size[0] > 0 and face_crop.size[1] > 0:
                                # Dodanie wymiaru wsadu (1, 3, 224, 224) i transfer na urządzenie klasyfikatora
                                input_tensor = preprocess(face_crop).unsqueeze(0).to(classifier_device)
                                # Wyłączenie śledzenia gradientów przyspiesza inferencję i zmniejsza zużycie pamięci
                                with torch.no_grad():
                                    outputs = model(input_tensor)
                                    # Konwersja surowych logitów na rozkład prawdopodobieństw Softmax
                                    probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
                                    conf, pred_idx = torch.max(probabilities, 0)
                                    emocja_str = EMOCJE[pred_idx.item()]
                                    label_text = f'{emocja_str}: {conf.item() * 100:.1f}%'

                        cv2.putText(
                            frame,
                            label_text,
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 255, 0),
                            2,
                        )

            cv2.imshow('Detekcja twarzy', frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        # Zwolnienie uchwytu kamery i okien nawet przy przerwaniu pętli wyjątkiem
        cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
