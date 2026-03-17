"""
Smart Stethoscope — Copy Test Samples
=======================================
Copies representative ICBHI samples to data/test_samples/ for
simulation mode testing with real audio instead of synthetic signals.

Usage:
    python scripts/copy_test_samples.py --data-dir data/icbhi
"""

import sys
import shutil
import argparse
import numpy as np
from pathlib import Path
from collections import defaultdict

PROJECT_ROOT = Path(__file__).parent.parent


def copy_test_samples(data_dir, num_per_class=2):
    """
    Copy representative samples from ICBHI dataset to test_samples/.
    
    Picks samples from each class based on their dominant annotation label.
    """
    import soundfile as sf
    
    data_dir = Path(data_dir)
    output_dir = PROJECT_ROOT / "data" / "test_samples"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("  Smart Stethoscope — Copy Test Samples")
    print("=" * 60)
    
    # Parse all annotations to find class-representative files
    class_files = defaultdict(list)  # label -> [(file_stem, segment_count)]
    class_names = {0: "normal", 1: "crackle", 2: "wheeze", 3: "both"}
    
    wav_files = sorted(data_dir.glob("*.wav"))
    print(f"\n  Scanning {len(wav_files)} audio files...")
    
    for wav_file in wav_files:
        ann_file = wav_file.with_suffix('.txt')
        if not ann_file.exists():
            continue
        
        labels_in_file = []
        try:
            with open(ann_file, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 4:
                        continue
                    crackle = int(parts[2])
                    wheeze = int(parts[3])
                    
                    if crackle == 0 and wheeze == 0:
                        labels_in_file.append(0)
                    elif crackle == 1 and wheeze == 0:
                        labels_in_file.append(1)
                    elif crackle == 0 and wheeze == 1:
                        labels_in_file.append(2)
                    else:
                        labels_in_file.append(3)
        except Exception:
            continue
        
        if labels_in_file:
            # Dominant label for this recording
            dominant = max(set(labels_in_file), key=labels_in_file.count)
            class_files[dominant].append((wav_file, len(labels_in_file)))
    
    # Sort by segment count (prefer files with more segments)
    for label in class_files:
        class_files[label].sort(key=lambda x: x[1], reverse=True)
    
    # Copy samples
    copied = 0
    for label, name in class_names.items():
        files = class_files.get(label, [])
        if not files:
            print(f"\n  ⚠️  No files found for class '{name}'")
            continue
        
        n_copy = min(num_per_class, len(files))
        print(f"\n  {name.upper()} — copying {n_copy} sample(s):")
        
        for i in range(n_copy):
            src_wav = files[i][0]
            seg_count = files[i][1]
            
            # Name format: class_patientID.wav
            dst_name = f"{name}_{src_wav.stem}.wav"
            dst_path = output_dir / dst_name
            
            shutil.copy2(str(src_wav), str(dst_path))
            
            # Also copy annotation if it exists
            src_ann = src_wav.with_suffix('.txt')
            if src_ann.exists():
                shutil.copy2(str(src_ann),
                           str(output_dir / f"{name}_{src_ann.stem}.txt"))
            
            try:
                info = sf.info(str(src_wav))
                print(f"    ✅ {dst_name} ({info.duration:.1f}s, "
                      f"{seg_count} segments)")
            except Exception:
                print(f"    ✅ {dst_name} ({seg_count} segments)")
            
            copied += 1
    
    print(f"\n{'=' * 60}")
    print(f"  ✅ Copied {copied} test samples to: {output_dir}")
    print(f"\n  These will be used by simulation mode instead of")
    print(f"  synthetic signals for more realistic testing.")
    print(f"\n  Test: python tests/simulate_stethoscope.py")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Copy ICBHI test samples for simulation mode")
    parser.add_argument('--data-dir', type=str, required=True,
                        help='Path to ICBHI 2017 dataset directory')
    parser.add_argument('--num-per-class', type=int, default=2,
                        help='Number of samples per class (default: 2)')
    args = parser.parse_args()
    
    copy_test_samples(args.data_dir, args.num_per_class)
