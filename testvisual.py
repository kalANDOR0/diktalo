import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.transforms as T
from torchvision import models

# ==========================================
# 1. BEÁLLÍTÁSOK
# ==========================================
MODEL_DIR = Path("results_resnet18")
TEST_DIR = Path("processed_dataset/test")
TRAIN_DIR = Path("processed_dataset/train")
OUT_IMG_DIR = MODEL_DIR / "test_kepek"

MODEL_TYPE = "resnet18"  # "resnet18" vagy "baseline_cnn"
NUM_SAMPLES = 10         # Hány darab véletlen tesztfájlból készítsen képet
SEED = 42

SAMPLE_RATE = 16000
TARGET_LEN = int(SAMPLE_RATE * 1.5)
DEVICE = torch.device("cpu")


# ==========================================
# 2. SEGÉDFÜGGVÉNYEK ÉS MODELL BETÖLTÉSE
# ==========================================
def load_phonetic_dict() -> dict:
    mapping = {}
    for csv_path, col in [("data/magyarabc.csv", "Betű"), ("data/magyar123.csv", "Szám")]:
        p = Path(csv_path)
        if p.exists():
            df = pd.read_csv(p, dtype=str)
            for k, v in zip(df[col], df["Hívószó"]):
                mapping[str(k).strip().lower()] = str(v).strip()
    return mapping


class BaselineAudioCNN(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.4), nn.Linear(256, num_classes))

    def forward(self, x):
        return self.classifier(self.features(x))


class ResNet18Audio(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.backbone = models.resnet18(weights=None)
        old_conv = self.backbone.conv1
        self.backbone.conv1 = nn.Conv2d(
            1, old_conv.out_channels, kernel_size=old_conv.kernel_size,
            stride=old_conv.stride, padding=old_conv.padding, bias=False,
        )
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.3), nn.Linear(self.backbone.fc.in_features, num_classes)
        )

    def forward(self, x):
        return self.backbone(x)


mel_spec = T.MelSpectrogram(sample_rate=SAMPLE_RATE, n_fft=1024, hop_length=256, n_mels=64)
amp_to_db = T.AmplitudeToDB(top_db=80.0)


def wav_to_spectrogram(wav_path: Path):
    """Beolvassa a WAV fájlt és visszaadja a nyers dB és a normalizált spektrogramot."""
    audio, _ = sf.read(wav_path, dtype="float32")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    if len(audio) > TARGET_LEN:
        audio = audio[:TARGET_LEN]
    elif len(audio) < TARGET_LEN:
        pad = TARGET_LEN - len(audio)
        audio = np.pad(audio, (pad // 2, pad - pad // 2), mode="constant")

    spec_db = amp_to_db(mel_spec(torch.from_numpy(audio).unsqueeze(0)))
    spec_norm = (spec_db - spec_db.mean()) / (spec_db.std() + 1e-6)
    return spec_db.squeeze().numpy(), spec_norm.unsqueeze(0)


def get_gradcam(model, input_tensor: torch.Tensor, target_idx: int) -> np.ndarray:
    grads, acts = [], []
    layer = model.backbone.layer4[-1] if MODEL_TYPE == "resnet18" else model.features[-2]

    h1 = layer.register_forward_hook(lambda m, i, o: acts.append(o.detach()))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: grads.append(go[0].detach()))

    model.zero_grad()
    out = model(input_tensor)
    out[0, target_idx].backward()
    h1.remove()
    h2.remove()

    weights = grads[0][0].mean(dim=(1, 2))
    cam = torch.zeros(acts[0][0].shape[1:])
    for w, a in zip(weights, acts[0][0]):
        cam += w * a

    cam = F.relu(cam).unsqueeze(0).unsqueeze(0)
    cam = F.interpolate(cam, size=input_tensor.shape[2:], mode="bilinear", align_corners=False)
    cam_np = cam.squeeze().numpy()
    return cam_np / cam_np.max() if cam_np.max() > 0 else cam_np


# ==========================================
# 3. TESZTELÉS ÉS KÉPEK GENERÁLÁSA
# ==========================================
def main():
    random.seed(SEED)
    OUT_IMG_DIR.mkdir(parents=True, exist_ok=True)
    phonetic_dict = load_phonetic_dict()

    with open(MODEL_DIR / "label_map.json", "r", encoding="utf-8") as f:
        idx_to_label = {int(k): v for k, v in json.load(f).items()}

    num_classes = len(idx_to_label)
    model = ResNet18Audio(num_classes) if MODEL_TYPE == "resnet18" else BaselineAudioCNN(num_classes)
    model.load_state_dict(torch.load(MODEL_DIR / "best_model.pt", map_location=DEVICE))
    model.eval()

    all_test_files = sorted(TEST_DIR.rglob("*.wav"))
    chosen_files = random.sample(all_test_files, min(NUM_SAMPLES, len(all_test_files)))

    for i, wav_path in enumerate(chosen_files, 1):
        true_code = wav_path.parent.name.lower()
        true_word = phonetic_dict.get(true_code, true_code.upper())

        spec_db, input_tensor = wav_to_spectrogram(wav_path)

        with torch.no_grad():
            probs = torch.softmax(model(input_tensor), dim=1)[0].numpy()

        pred_idx = int(np.argmax(probs))
        pred_code = idx_to_label[pred_idx]
        pred_word = phonetic_dict.get(pred_code, pred_code.upper())
        conf = probs[pred_idx] * 100

        cam = get_gradcam(model, input_tensor, pred_idx)

        # Keresünk egy tiszta referencia hangot a tippelt osztályból az összehasonlításhoz
        ref_files = sorted((TRAIN_DIR / pred_code).glob("*clean.wav"))
        if not ref_files:
            ref_files = sorted((TEST_DIR / pred_code).glob("*clean.wav"))
        ref_spec_db = wav_to_spectrogram(ref_files[0])[0] if ref_files else np.zeros_like(spec_db)

        # Ábra kirajzolása
        is_correct = true_code == pred_code
        status_text = "HELYES" if is_correct else "TÉVES"
        title_color = "green" if is_correct else "crimson"

        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        fig.suptitle(
            f"[{status_text}]  Valódi: {true_code.upper()} ({true_word})   |   "
            f"Tippelt: {pred_code.upper()} ({pred_word}) — {conf:.1f}%\n"
            f"Fájl: {wav_path.name}",
            fontsize=12, fontweight="bold", color=title_color,
        )

        axes[0].imshow(spec_db, aspect="auto", origin="lower", cmap="magma")
        axes[0].set_title(f"1. Bemeneti hang képe\n(Valódi: {true_word})")
        axes[0].set_xlabel("Idő")
        axes[0].set_ylabel("Frekvencia (Mel)")

        axes[1].imshow(spec_db, aspect="auto", origin="lower", cmap="gray")
        axes[1].imshow(cam, aspect="auto", origin="lower", cmap="jet", alpha=0.55)
        axes[1].set_title("2. Hol figyelt a háló?\n(Grad-CAM hőtérkép)")
        axes[1].set_xlabel("Idő")

        axes[2].imshow(ref_spec_db, aspect="auto", origin="lower", cmap="magma")
        axes[2].set_title(f"3. Ilyen lenne a tippelt hang\n(Tiszta referencia: {pred_word})")
        axes[2].set_xlabel("Idő")

        plt.tight_layout()
        save_file = OUT_IMG_DIR / f"{i:02d}_{status_text}_{true_code}_tipp_{pred_code}.png"
        plt.savefig(save_file, dpi=150)
        plt.close()
        print(f"Mentve: {save_file.name}")


if __name__ == "__main__":
    main()