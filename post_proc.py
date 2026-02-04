import numpy as np
import scipy.signal
import csv
from typing import List

# Writes labeled segments to a CSV with audio file ID
def export_segments_to_csv(segments: List, file: str, out_path: str) -> None:
    file_id = file.rsplit('/', 1)[-1].split('.')[0]

    with open(out_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        for start, end, label in segments:
            writer.writerow([file_id, f"{start:.3f}", f"{end:.3f}", label])

# Converts frame-level labels into (start, end, label) segment tuples
def convert_frames_to_segments(labels: np.ndarray, hop: float = 0.01) -> List:
    segments = []
    start_idx = 0
    current = labels[0]

    for idx in range(1, len(labels)):
        if labels[idx] != current:
            start_time = start_idx * hop
            end_time = idx * hop
            label_text = 'foreground' if current else 'background'
            segments.append((start_time, end_time, label_text))
            start_idx = idx
            current = labels[idx]

    # Handle last segment
    segments.append((start_idx * hop, len(labels) * hop, 'foreground' if current else 'background'))

    return segments

# Smooths label sequence by removing short noise and flipping brief segments
def smooth_label_sequence(labels: np.ndarray, kernel_size: int = 11, min_frames_per_segment: int = 7):
    filtered = scipy.signal.medfilt(labels, kernel_size)
    processed = filtered.copy()

    active_value = processed[0]
    count = 1

    for idx in range(1, len(processed)):
        if processed[idx] == active_value:
            count += 1
        else:
            # Flip short segments
            if count < min_frames_per_segment:
                processed[idx - count:idx] = 1 - active_value
            active_value = processed[idx]
            count = 1

    return processed
