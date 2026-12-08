import random
from pathlib import Path
from audiomentations import (
    AddBackgroundNoise,
    AddGaussianSNR,
    BandPassFilter,
    Compose,
    PitchShift,
    Shift,
    TanhDistortion,
)
import librosa
import numpy as np
import pandas as pd
import soundfile as sf

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
TARGET_SR = 16000

SPEAKER_SPLITS = {
    "Tamas": "train",
    "Noemi": "test",
    "gugli": "val",
    "M1": "train",
    "F1": "train",
    "M2": "test",
    "F2": "test",
    "M3": "val",
    "F3": "val"
}


def build_radio_augmenter(noise_dir: str, min_snr: float, max_snr: float):
    return Compose([
        Shift(min_shift=-0.15, max_shift=0.15, rollover=False, fade_duration=0.01, p=0.7),
        PitchShift(min_semitones=-4.5, max_semitones=4.5, p=0.5),
        AddBackgroundNoise(
            sounds_path=noise_dir,
            min_snr_db=min_snr,
            max_snr_db=max_snr,
            noise_rms="relative",
            p=0.9,
        ),
        BandPassFilter(
            min_center_freq=1800,
            max_center_freq=1900,
            min_bandwidth_fraction=1.5,
            max_bandwidth_fraction=1.7,
            p=0.85,
        ),
        TanhDistortion(min_distortion=0.05, max_distortion=0.25, p=0.5),
        AddGaussianSNR(min_snr_db=15.0, max_snr_db=30.0, p=0.5),
    ])


def process_dataset(
    raw_root: str = "rawtts",
    train_noise_dir: str = "noises/train",
    test_noise_dir: str = "noises/test",
    output_dir: str = "processed_dataset",
    aug_per_file: int = 25,
):
    raw_path = Path(raw_root)
    out_root = Path(output_dir)

    augmenters = {
        "train": build_radio_augmenter(train_noise_dir, min_snr=3.0, max_snr=20.0),
        "val": build_radio_augmenter(test_noise_dir, min_snr=5.0, max_snr=15.0),
        "test": build_radio_augmenter(test_noise_dir, min_snr=5.0, max_snr=15.0),
    }

    records = []

    # Rekurzív keresés: rawtts / <forras> / <beszelo> / <cimke>.wav
    for wav_file in sorted(raw_path.rglob("*.wav")):
        label = wav_file.stem.lower()  # pl. "0", "1", "aladar"
        speaker = wav_file.parent.name  # pl. "Tamas", "Noemi"
        source = wav_file.parent.parent.name  # pl. "edgehu"

        split = SPEAKER_SPLITS.get(speaker, "train")
        split_dir = out_root / split / label
        split_dir.mkdir(parents=True, exist_ok=True)

        # Betöltés és átmintavételezés 16 kHz-re
        audio, sr = sf.read(wav_file, dtype="float32")
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        if sr != TARGET_SR:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=TARGET_SR)

        # Peak normalizálás (hogy minden TTS hang azonos hangerőről induljon)
        max_val = np.max(np.abs(audio))
        if max_val > 0:
            audio = audio / max_val * 0.9

        # 1. Tiszta fájl mentése egyedi névvel (hogy ne írják felül egymást!)
        base_name = f"{source}_{speaker}_{label}"
        clean_file = split_dir / f"{base_name}_clean.wav"
        sf.write(clean_file, audio, TARGET_SR)

        records.append({
            "filepath": str(clean_file),
            "label": label,
            "speaker": speaker,
            "source": source,
            "split": split,
            "is_augmented": False,
        })

        # 2. Zajosított variánsok generálása a megfelelő zajmappából
        aug_pipeline = augmenters[split]
        for i in range(aug_per_file):
            aug_audio = aug_pipeline(samples=audio, sample_rate=TARGET_SR)
            aug_file = split_dir / f"{base_name}_aug_{i+1:02d}.wav"
            sf.write(aug_file, aug_audio, TARGET_SR)

            records.append({
                "filepath": str(aug_file),
                "label": label,
                "speaker": speaker,
                "source": source,
                "split": split,
                "is_augmented": True,
            })

    df = pd.DataFrame(records)
    df.to_csv(out_root / "manifest.csv", index=False)
    print(f"Kész! Összes generált hangminta: {len(df)}")
    print(df.groupby(["split", "speaker", "is_augmented"]).size())


if __name__ == "__main__":
    process_dataset()