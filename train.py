import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import soundfile as sf
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, Dataset
import torchaudio.transforms as T
from torchvision import models
torch.backends.cudnn.enabled = False
# ==========================================
# 1. HIPERPARAMÉTEREK ÉS KONFIGURÁCIÓ
# ==========================================
CONFIG = {
    "seed": 42,
    "manifest_path": "processed_dataset/manifest.csv",
    "output_dir": "results_resnet18",  # Módosítsd pl. "results_baseline" névre a 2. futtatáskor
    "model_type": "resnet18",    #"baseline_cnn",      # Választható: "baseline_cnn" vagy "resnet18"
    "sample_rate": 16000,
    "duration_sec": 1.5,               # Minden hangot 1.5 mp-re (24000 minta) igazítunk
    "n_mels": 64,
    "n_fft": 1024,
    "hop_length": 256,
    "batch_size": 32,
    "epochs": 35,
    "learning_rate": 1e-3,
    "weight_decay": 1e-4,
    "patience": 7,                     # Early stopping türelmi idő (epoch)
}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ==========================================
# 2. DATASET ÉS SPEKTROGRAM ELŐÁLLÍTÁS
# ==========================================
class PhoneticAudioDataset(Dataset):
    def __init__(self, df: pd.DataFrame, config: dict, is_train: bool = False):
        self.df = df.reset_index(drop=True)
        self.sr = config["sample_rate"]
        self.target_len = int(self.sr * config["duration_sec"])
        self.is_train = is_train

        self.mel_spec = T.MelSpectrogram(
            sample_rate=self.sr,
            n_fft=config["n_fft"],
            hop_length=config["hop_length"],
            n_mels=config["n_mels"],
        )
        self.amplitude_to_db = T.AmplitudeToDB(top_db=80.0)

        # SpecAugment: frekvencia- és idősávok véletlenszerű kitakarása tanításkor
        self.freq_mask = T.FrequencyMasking(freq_mask_param=8)
        self.time_mask = T.TimeMasking(time_mask_param=12)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        audio, sr = sf.read(row["filepath"], dtype="float32")
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)

        # Fix hosszra vágás vagy csenddel való kitöltés (padding)
        if len(audio) > self.target_len:
            audio = audio[: self.target_len]
        elif len(audio) < self.target_len:
            pad_total = self.target_len - len(audio)
            pad_left = pad_total // 2
            pad_right = pad_total - pad_left
            audio = np.pad(audio, (pad_left, pad_right), mode="constant")

        waveform = torch.from_numpy(audio).unsqueeze(0)  # [1, target_len]
        spec = self.mel_spec(waveform)
        spec_db = self.amplitude_to_db(spec)

        # Példányonkénti standardizálás (0 átlag, 1 szórás)
        spec_db = (spec_db - spec_db.mean()) / (spec_db.std() + 1e-6)

        if self.is_train:
            spec_db = self.freq_mask(spec_db)
            spec_db = self.time_mask(spec_db)

        label = torch.tensor(row["label_idx"], dtype=torch.long)
        return spec_db, label


# ==========================================
# 3. NEURÁLIS HÁLÓZATI ARCHITEKTÚRÁK
# ==========================================
class BaselineAudioCNN(nn.Module):
    """Egyszerű 4 rétegű 2D CNN baseline modell spektrogramokra."""
    def __init__(self, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class ResNet18Audio(nn.Module):
    """ImageNet-en előtanított ResNet18 transfer learninghez."""
    def __init__(self, num_classes: int):
        super().__init__()
        self.backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        # 1 csatornás (szürkeárnyalatos) spektrogram fogadására módosítjuk az első réteget
        old_conv = self.backbone.conv1
        self.backbone.conv1 = nn.Conv2d(
            1, old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=False,
        )
        with torch.no_grad():
            self.backbone.conv1.weight[:] = old_conv.weight.mean(dim=1, keepdim=True)

        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, num_classes),
        )

    def forward(self, x):
        return self.backbone(x)


def build_model(model_type: str, num_classes: int) -> nn.Module:
    if model_type == "baseline_cnn":
        return BaselineAudioCNN(num_classes)
    elif model_type == "resnet18":
        return ResNet18Audio(num_classes)
    raise ValueError(f"Ismeretlen modell típus: {model_type}")


# ==========================================
# 4. TANÍTÁS ÉS KIÉRTÉKELÉS
# ==========================================
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds, all_targets = [], []

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            total_loss += loss.item() * x.size(0)
            preds = logits.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(y.cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    acc = accuracy_score(all_targets, all_preds)
    return avg_loss, acc, np.array(all_targets), np.array(all_preds)


def plot_learning_curves(history: dict, save_path: Path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(history["train_loss"], label="Train Loss")
    ax1.plot(history["val_loss"], label="Val Loss")
    ax1.set_title("Loss alakulása")
    ax1.set_xlabel("Epoch")
    ax1.legend()

    ax2.plot(history["train_acc"], label="Train Acc")
    ax2.plot(history["val_acc"], label="Val Acc")
    ax2.set_title("Pontosság (Accuracy) alakulása")
    ax2.set_xlabel("Epoch")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_confusion_matrix(y_true, y_pred, class_names, save_path: Path):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(14, 12))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names
    )
    plt.title("Konfúziós Mátrix (Test halmaz)")
    plt.xlabel("Prediktált osztály")
    plt.ylabel("Valódi osztály")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def main():
    set_seed(CONFIG["seed"])
    out_dir = Path(CONFIG["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Eszköz: {device} | Modell: {CONFIG['model_type']}")

    # Manifest betöltése (dtype={"label": str} a számok és betűk keveredése miatt!)
    df = pd.read_csv(CONFIG["manifest_path"], dtype={"label": str})

    # Címkék kódolása (0..N-1)
    le = LabelEncoder()
    df["label_idx"] = le.fit_transform(df["label"])
    class_names = list(le.classes_)
    num_classes = len(class_names)

    # Címketérkép mentése (későbbi demóhoz / predikcióhoz)
    with open(out_dir / "label_map.json", "w", encoding="utf-8") as f:
        json.dump({i: cls for i, cls in enumerate(class_names)}, f, ensure_ascii=False, indent=2)

    # Train / Val / Test szétválasztás ellenőrzése
    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "val"]
    test_df = df[df["split"] == "test"]

    # Ha jelenleg még minden beszélő a 'train'-ben van, automatikus rétegzett felosztást csinálunk
    if len(val_df) == 0 or len(test_df) == 0:
        print(
            "\n[FIGYELEM] A manifest.csv-ben nincs külön 'val'/'test' beszélő!\n"
            "Átmenetileg 70/15/15 rétegzett felosztást alkalmazunk. A végleges projekthez\n"
            "mindenképp tegyél külön beszélőt / saját felvételt a 'test' halmazba!\n"
        )
        train_df, temp_df = train_test_split(
            df, test_size=0.30, stratify=df["label_idx"], random_state=CONFIG["seed"]
        )
        val_df, test_df = train_test_split(
            temp_df, test_size=0.50, stratify=temp_df["label_idx"], random_state=CONFIG["seed"]
        )

    print(f"Osztályok száma: {num_classes} | Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

    train_loader = DataLoader(
        PhoneticAudioDataset(train_df, CONFIG, is_train=True),
        batch_size=CONFIG["batch_size"], shuffle=True,
    )
    val_loader = DataLoader(
        PhoneticAudioDataset(val_df, CONFIG, is_train=False),
        batch_size=CONFIG["batch_size"], shuffle=False,
    )
    test_loader = DataLoader(
        PhoneticAudioDataset(test_df, CONFIG, is_train=False),
        batch_size=CONFIG["batch_size"], shuffle=False,
    )

    model = build_model(CONFIG["model_type"], num_classes).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=CONFIG["learning_rate"], weight_decay=CONFIG["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_loss = float("inf")
    patience_counter = 0

    for epoch in range(1, CONFIG["epochs"] + 1):
        model.train()
        running_loss = 0.0
        correct = 0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * x.size(0)
            correct += (logits.argmax(dim=1) == y).sum().item()

        train_loss = running_loss / len(train_loader.dataset)
        train_acc = correct / len(train_loader.dataset)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device)

        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        print(
            f"Epoch {epoch:02d}/{CONFIG['epochs']:02d} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}"
        )

        # Legjobb modell mentése és Early Stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), out_dir / "best_model.pt")
        else:
            patience_counter += 1
            if patience_counter >= CONFIG["patience"]:
                print(f"Early stopping aktiválva a(z) {epoch}. epoch után.")
                break

    # ==========================================
    # 5. VÉGLEGES TESZTELÉS ÉS ÁBRÁK MENTÉSE
    # ==========================================
    model.load_state_dict(torch.load(out_dir / "best_model.pt", map_location=device))
    test_loss, test_acc, y_true, y_pred = evaluate(model, test_loader, criterion, device)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)

    print("\n" + "=" * 50)
    print(f"VÉGLEGES TESZT EREDMÉNYEK ({CONFIG['model_type']})")
    print(f"Test Loss: {test_loss:.4f} | Accuracy: {test_acc:.4f}")
    print(f"Macro Precision: {prec:.4f} | Recall: {rec:.4f} | F1-score: {f1:.4f}")
    print("=" * 50)

    # Részletes osztályonkénti jelentés mentése (hibaelemzéshez!)
    report = classification_report(y_true, y_pred, target_names=class_names, zero_division=0)
    with open(out_dir / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(report)

    # Külön mérés tiszta vs. zajos tesztmintákon
    test_df = test_df.reset_index(drop=True)
    test_df["pred"] = y_pred
    test_df["correct"] = test_df["label_idx"] == test_df["pred"]
    for is_aug, group in test_df.groupby("is_augmented"):
        tag = "Zajos (augmented)" if is_aug else "Tiszta (clean)"
        print(f"  -> {tag} teszt pontosság: {group['correct'].mean():.4f} ({len(group)} minta)")

    plot_learning_curves(history, out_dir / "learning_curves.png")
    plot_confusion_matrix(y_true, y_pred, class_names, out_dir / "confusion_matrix.png")
    print(f"\nMinden ábra, riport és súlyfájl elmentve ide: {out_dir}/")


if __name__ == "__main__":
    main()