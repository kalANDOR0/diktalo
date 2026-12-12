import json
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn as nn
import torchaudio.transforms as T
from torchvision import models

# ==========================================
# BEÁLLÍTÁSOK
# ==========================================
HANG_FAJL = "test/aladzh4.wav"
MODEL_DIR = Path("cnnv2")  # "results_resnet18" vagy "results_baseline_cnn"
MODEL_TYPE = "baseline_cnn"               # "resnet18" vagy "baseline_cnn"
"""
MODEL_DIR = Path("ressnet")  
MODEL_TYPE = "resnet18"
"""
SAMPLE_RATE = 16000
TARGET_LEN = int(SAMPLE_RATE * 1.5)


class BaselineAudioCNN(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1, bias=False), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 2 * 4, 512, bias=False), nn.BatchNorm1d(512), nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes),
        )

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


def load_words() -> dict:
    words = {}
    for csv_path, col in [("data/magyarabc.csv", "Betű"), ("data/magyar123.csv", "Szám")]:
        if Path(csv_path).exists():
            df = pd.read_csv(csv_path, dtype=str)
            words.update({k.strip().lower(): v.strip() for k, v in zip(df[col], df["Hívószó"])})
    return words


with open(MODEL_DIR / "label_map.json", "r", encoding="utf-8") as f:
    idx_to_label = {int(k): v for k, v in json.load(f).items()}

words = load_words()
num_classes = len(idx_to_label)
model = ResNet18Audio(num_classes) if MODEL_TYPE == "resnet18" else BaselineAudioCNN(num_classes)
model.load_state_dict(torch.load(MODEL_DIR / "best_model.pt", map_location="cpu"))
model.eval()

audio, sr = sf.read(HANG_FAJL, dtype="float32")
if audio.ndim > 1:
    audio = np.mean(audio, axis=1)
if sr != SAMPLE_RATE:
    audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)

if len(audio) > TARGET_LEN:
    audio = audio[:TARGET_LEN]
elif len(audio) < TARGET_LEN:
    pad = TARGET_LEN - len(audio)
    audio = np.pad(audio, (pad // 2, pad - pad // 2), mode="constant")

mel = T.MelSpectrogram(sample_rate=SAMPLE_RATE, n_fft=1024, hop_length=256, n_mels=64)
to_db = T.AmplitudeToDB(top_db=80.0)

spec = to_db(mel(torch.from_numpy(audio).unsqueeze(0)))
spec = (spec - spec.mean()) / (spec.std() + 1e-6)

with torch.no_grad():
    probs = torch.softmax(model(spec.unsqueeze(0)), dim=1)[0].numpy()

top3 = np.argsort(probs)[::-1][:3]
best_code = idx_to_label[int(top3[0])]
best_word = words.get(best_code, best_code.upper())

print(f"\nModell: {MODEL_TYPE} | Fájl: {HANG_FAJL}")
print(f"Tipp: {best_code.upper()} ({best_word})  -->  {probs[top3[0]] * 100:.1f}%")
print("-" * 40)
for idx in top3:
    code = idx_to_label[int(idx)]
    word = words.get(code, "")
    print(f"  {code.upper():<4} ({word:<10}) : {probs[idx] * 100:.1f}%")