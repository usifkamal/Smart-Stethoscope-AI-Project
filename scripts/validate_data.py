"""
Smart Stethoscope — ICBHI Data Validation Script
==================================================
Validates the ICBHI 2017 dataset before training.
Checks for corrupted, missing, or mismatched files.

Usage:
    python scripts/validate_data.py --data-dir data/icbhi
"""

import sys
import argparse
import numpy as np
from pathlib import Path
from collections import Counter

PROJECT_ROOT = Path(__file__).parent.parent


def validate_icbhi_dataset(data_dir):
    """Validate ICBHI 2017 dataset integrity."""
    import soundfile as sf
    
    data_dir = Path(data_dir)
    
    print("=" * 60)
    print("  Smart Stethoscope — ICBHI Dataset Validator")
    print("=" * 60)
    print(f"\n  Data directory: {data_dir}")
    
    if not data_dir.exists():
        print(f"\n  ❌ Directory does not exist: {data_dir}")
        return False
    
    # ── File inventory ──
    wav_files = sorted(data_dir.glob("*.wav"))
    txt_files = sorted(data_dir.glob("*.txt"))
    
    wav_stems = {f.stem for f in wav_files}
    txt_stems = {f.stem for f in txt_files}
    
    print(f"\n  Files found:")
    print(f"    WAV files: {len(wav_files)}")
    print(f"    TXT files: {len(txt_files)}")
    
    # Check for mismatches
    wav_only = wav_stems - txt_stems
    txt_only = txt_stems - wav_stems
    matched = wav_stems & txt_stems
    
    print(f"\n  Matched pairs: {len(matched)}")
    
    if wav_only:
        print(f"  ⚠️  WAV without annotation ({len(wav_only)}):")
        for name in sorted(list(wav_only))[:5]:
            print(f"      {name}.wav")
        if len(wav_only) > 5:
            print(f"      ... and {len(wav_only) - 5} more")
    
    if txt_only:
        print(f"  ⚠️  Annotation without WAV ({len(txt_only)}):")
        for name in sorted(list(txt_only))[:5]:
            print(f"      {name}.txt")
        if len(txt_only) > 5:
            print(f"      ... and {len(txt_only) - 5} more")
    
    # ── Audio file validation ──
    print(f"\n  Validating audio files...")
    
    corrupted = []
    valid_count = 0
    total_duration = 0
    sample_rates = Counter()
    
    from tqdm import tqdm
    
    for wav_file in tqdm(wav_files, desc="  Checking WAVs", unit="file"):
        try:
            info = sf.info(str(wav_file))
            if info.frames < 100:
                corrupted.append((wav_file.name, "Too short (< 100 frames)"))
                continue
            valid_count += 1
            total_duration += info.duration
            sample_rates[info.samplerate] += 1
        except Exception as e:
            corrupted.append((wav_file.name, str(e)))
    
    print(f"\n  Audio validation:")
    print(f"    ✅ Valid: {valid_count}")
    if corrupted:
        print(f"    ❌ Corrupted/unreadable: {len(corrupted)}")
        for name, reason in corrupted[:10]:
            print(f"       {name}: {reason}")
        if len(corrupted) > 10:
            print(f"       ... and {len(corrupted) - 10} more")
    
    print(f"\n    Total duration: {total_duration / 3600:.1f} hours")
    print(f"    Average duration: {total_duration / max(valid_count, 1):.1f} seconds")
    print(f"    Sample rates: {dict(sample_rates)}")
    
    # ── Annotation validation ──
    print(f"\n  Validating annotations...")
    
    label_counts = Counter()
    total_segments = 0
    annotation_errors = []
    
    for txt_file in txt_files:
        if txt_file.stem not in wav_stems:
            continue
        try:
            with open(txt_file, 'r') as f:
                for line_num, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split()
                    if len(parts) < 4:
                        annotation_errors.append(
                            (txt_file.name, f"Line {line_num}: insufficient columns"))
                        continue
                    try:
                        start = float(parts[0])
                        end = float(parts[1])
                        crackle = int(parts[2])
                        wheeze = int(parts[3])
                        
                        if crackle == 0 and wheeze == 0:
                            label_counts['Normal'] += 1
                        elif crackle == 1 and wheeze == 0:
                            label_counts['Crackle'] += 1
                        elif crackle == 0 and wheeze == 1:
                            label_counts['Wheeze'] += 1
                        else:
                            label_counts['Both'] += 1
                        
                        total_segments += 1
                    except ValueError as e:
                        annotation_errors.append(
                            (txt_file.name, f"Line {line_num}: {e}"))
        except Exception as e:
            annotation_errors.append((txt_file.name, str(e)))
    
    print(f"    Total annotated segments: {total_segments}")
    
    if annotation_errors:
        print(f"    ⚠️  Annotation errors: {len(annotation_errors)}")
        for name, err in annotation_errors[:5]:
            print(f"       {name}: {err}")
    
    # ── Class distribution ──
    print(f"\n  Class Distribution:")
    
    total = sum(label_counts.values())
    class_order = ["Normal", "Crackle", "Wheeze", "Both"]
    
    for name in class_order:
        count = label_counts.get(name, 0)
        pct = (count / total * 100) if total > 0 else 0
        bar = "█" * int(pct / 2) + "░" * (50 - int(pct / 2))
        print(f"    {name:<8}: {count:>5} ({pct:>5.1f}%) {bar}")
    
    # ── Summary ──
    print(f"\n{'=' * 60}")
    all_ok = not corrupted and not wav_only and not annotation_errors
    
    if all_ok:
        print(f"  ✅ Dataset is clean! Ready for training.")
    else:
        issues = len(corrupted) + len(wav_only) + len(annotation_errors)
        print(f"  ⚠️  Found {issues} issue(s), but training can proceed.")
        print(f"      The training script will skip problematic files.")
    
    print(f"\n  To train: python scripts/train_model.py --data-dir {data_dir}")
    print("=" * 60)
    
    return all_ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Validate ICBHI 2017 dataset for training")
    parser.add_argument('--data-dir', type=str, required=True,
                        help='Path to ICBHI 2017 dataset directory')
    args = parser.parse_args()
    
    validate_icbhi_dataset(args.data_dir)
