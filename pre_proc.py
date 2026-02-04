import numpy as np
import librosa
import os
from typing import List, Tuple

# Returns full paths of all files inside a directory
def list_directory_files(dir_path: str) -> List[str]:
    wav_files = []
    for root, _, files in os.walk(dir_path):
        for f in files:
            if f.lower().endswith(".wav"):
                wav_files.append(os.path.join(root, f))
    return wav_files

# Extracts MFCC features and log-energy per frame from a WAV audio file
def extract_audio_features(audio_path: str, sr: int = 22050, frame_len: float = 0.03, hop: float = 0.015, n_mfcc: int = 20) -> np.ndarray:
    y, sr = librosa.load(audio_path, sr=sr)

    win_length = int(frame_len * sr)
    hop_length = int(hop * sr)

    # Compute MFCCs for each frame
    mfcc_feats = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc, n_fft=win_length, hop_length=hop_length)

    # Compute frame-level energy
    energy = librosa.feature.rms(y=y, frame_length=win_length, hop_length=hop_length)

    # Combine MFCCs and energy features, then transpose to shape (num_frames, num_features)
    all_feats = np.vstack([mfcc_feats, energy]).T

    return all_feats

# Processes speech and noise files, using their paths
def process_audio_files(paths: List[str], label_value: int, all_data: List[np.ndarray], all_labels: List[int]) -> Tuple[List[np.ndarray], List[int]]:
    for path in paths:
        feats = extract_audio_features(path)
        all_data.append(feats)
        all_labels.extend([label_value] * feats.shape[0])
    return all_data, all_labels

# Loads data and labels from a structured dataset directory
def load_audio_dataset(data_path: str) -> Tuple[np.ndarray, np.ndarray]:
    speech_paths = list_directory_files(os.path.join(data_path, "speech"))
    noise_paths = list_directory_files(os.path.join(data_path, "noise"))

    all_data = []
    all_labels = []

    # Process audio files
    all_data, all_labels = process_audio_files(speech_paths, 1, all_data, all_labels)
    all_data, all_labels = process_audio_files(noise_paths, 0, all_data, all_labels)

    x = np.vstack(all_data)
    y = np.array(all_labels).reshape(-1, 1)

    return x, y.ravel()