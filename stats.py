#!/usr/bin/env python3
"""Print statistics about processed models in the output directory."""

import json
from collections import defaultdict
from pathlib import Path
import numpy as np


def load_manifest(output_dir: Path) -> dict:
    """Load the database manifest."""
    manifest_path = output_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"No manifest found at {manifest_path}")
    with open(manifest_path) as f:
        return json.load(f)


def load_model_summary(model_dir: Path) -> dict:
    """Load a model's summary.json."""
    summary_path = model_dir / "summary.json"
    if not summary_path.exists():
        return None
    with open(summary_path) as f:
        return json.load(f)


def load_vessel_metadata(vessel_dir: Path) -> dict:
    """Load a vessel's metadata from data.npz."""
    data_path = vessel_dir / "data.npz"
    if not data_path.exists():
        return None
    try:
        data = np.load(data_path)
        return {
            'num_slices': data['images'].shape[0],
        }
    except Exception:
        return None


def parse_model_name(name: str) -> dict:
    """Parse model name like '0001_H_AO_SVD' into components."""
    parts = name.split('_')
    if len(parts) >= 4:
        return {
            'id': parts[0],
            'species': 'Human' if parts[1] == 'H' else 'Animal',
            'anatomy_code': parts[2],
            'source': parts[3] if len(parts) > 3 else 'Unknown',
        }
    return {'id': name, 'species': 'Unknown', 'anatomy_code': 'Unknown', 'source': 'Unknown'}


def get_anatomy_name(code: str) -> str:
    """Convert anatomy code to full name."""
    anatomy_map = {
        'AO': 'Aorta',
        'CORO': 'Coronary',
        'PULM': 'Pulmonary',
        'CEREB': 'Cerebral',
        'CERE': 'Cerebral',
        'ABD': 'Abdominal',
        'CARO': 'Carotid',
        'FEM': 'Femoral',
        'RENA': 'Renal',
        'ILIA': 'Iliac',
    }
    return anatomy_map.get(code, code)


def print_stats(output_dir: str = "./output"):
    """Print statistics about processed models."""
    output_path = Path(output_dir)

    if not output_path.exists():
        print(f"Output directory not found: {output_dir}")
        return

    # Scan directories to find all models (directories with data.npz files inside)
    model_names = []
    for item in sorted(output_path.iterdir()):
        if item.is_dir():
            # Check if it has any vessel subdirectories with data.npz
            has_data = any(
                (vessel_dir / "data.npz").exists()
                for vessel_dir in item.iterdir()
                if vessel_dir.is_dir()
            )
            if has_data:
                model_names.append(item.name)

    # Try to load manifest for config info (optional)
    manifest = None
    try:
        manifest = load_manifest(output_path)
    except FileNotFoundError:
        pass

    print("=" * 60)
    print("VMR SEGMENTATION DATABASE STATISTICS")
    print("=" * 60)
    if manifest:
        print(f"Generated at: {manifest.get('generated_at', 'Unknown')}")
    print()

    # Config summary
    config = manifest.get('config', {}) if manifest else {}
    if config:
        print("CONFIGURATION")
        print("-" * 40)
        print(f"Image size: {config.get('image_size_px', 'N/A')}px ({config.get('image_size_cm', 'N/A')}cm)")
        print(f"Sampling distance: {config.get('sampling_distance', 'N/A')}cm")
        print(f"Rotation angles: {config.get('rotation_angles', 'N/A')}")
        print(f"Modalities: {config.get('modalities', 'N/A')}")
        print()

    # Per-model analysis
    anatomy_counts = defaultdict(int)
    species_counts = defaultdict(int)
    modality_counts = defaultdict(int)
    source_counts = defaultdict(int)

    total_slices = 0
    total_vessels = 0
    slices_per_model = []
    vessels_per_model = []
    slices_per_vessel = []

    for model_name in model_names:
        model_dir = output_path / model_name
        summary = load_model_summary(model_dir)

        parsed = parse_model_name(model_name)
        anatomy_counts[get_anatomy_name(parsed['anatomy_code'])] += 1
        species_counts[parsed['species']] += 1
        source_counts[parsed['source']] += 1

        if summary:
            modality = summary.get('modality', 'Unknown')
            modality_counts[modality] += 1

        # Count slices directly from NPZ files
        model_slices = 0
        model_vessels = 0
        for vessel_dir in model_dir.iterdir():
            if vessel_dir.is_dir():
                metadata = load_vessel_metadata(vessel_dir)
                if metadata:
                    num_slices = metadata.get('num_slices', 0)
                    slices_per_vessel.append(num_slices)
                    model_slices += num_slices
                    model_vessels += 1

        total_slices += model_slices
        total_vessels += model_vessels
        slices_per_model.append(model_slices)
        vessels_per_model.append(model_vessels)

    num_models = len(model_names)

    # Overall stats
    print("OVERALL STATISTICS")
    print("-" * 40)
    print(f"Total models processed: {num_models}")
    print(f"Total slices generated: {total_slices}")
    print(f"Total vessels: {total_vessels}")
    print()

    # Print breakdowns
    print("BY ANATOMY")
    print("-" * 40)
    for anatomy, count in sorted(anatomy_counts.items(), key=lambda x: -x[1]):
        pct = count / num_models * 100
        print(f"  {anatomy:20s}: {count:4d} ({pct:5.1f}%)")
    print()

    print("BY SPECIES")
    print("-" * 40)
    for species, count in sorted(species_counts.items(), key=lambda x: -x[1]):
        pct = count / num_models * 100
        print(f"  {species:20s}: {count:4d} ({pct:5.1f}%)")
    print()

    print("BY MODALITY")
    print("-" * 40)
    for modality, count in sorted(modality_counts.items(), key=lambda x: -x[1]):
        pct = count / num_models * 100
        print(f"  {modality:20s}: {count:4d} ({pct:5.1f}%)")
    print()

    print("BY SOURCE")
    print("-" * 40)
    for source, count in sorted(source_counts.items(), key=lambda x: -x[1]):
        pct = count / num_models * 100
        print(f"  {source:20s}: {count:4d} ({pct:5.1f}%)")
    print()

    # Numerical statistics
    print("SLICE STATISTICS")
    print("-" * 40)
    if slices_per_model:
        print(f"Slices per model:")
        print(f"  Mean:   {np.mean(slices_per_model):.1f}")
        print(f"  Median: {np.median(slices_per_model):.1f}")
        print(f"  Min:    {np.min(slices_per_model)}")
        print(f"  Max:    {np.max(slices_per_model)}")
        print(f"  Std:    {np.std(slices_per_model):.1f}")
    if vessels_per_model:
        print(f"Vessels (branches) per model:")
        print(f"  Mean:   {np.mean(vessels_per_model):.1f}")
        print(f"  Median: {np.median(vessels_per_model):.1f}")
        print(f"  Min:    {np.min(vessels_per_model)}")
        print(f"  Max:    {np.max(vessels_per_model)}")
    if slices_per_vessel:
        print(f"Slices per vessel:")
        print(f"  Mean:   {np.mean(slices_per_vessel):.1f}")
        print(f"  Median: {np.median(slices_per_vessel):.1f}")
        print(f"  Min:    {np.min(slices_per_vessel)}")
        print(f"  Max:    {np.max(slices_per_vessel)}")
    print()

    # Disk usage
    print("DISK USAGE")
    print("-" * 40)
    total_size = sum(f.stat().st_size for f in output_path.rglob('*') if f.is_file())
    npz_size = sum(f.stat().st_size for f in output_path.rglob('*.npz'))
    png_size = sum(f.stat().st_size for f in output_path.rglob('*.png'))
    json_size = sum(f.stat().st_size for f in output_path.rglob('*.json'))

    def fmt_size(size_bytes):
        if size_bytes < 1024:
            return f"{size_bytes} B"
        elif size_bytes < 1024 * 1024:
            return f"{size_bytes / 1024:.1f} KB"
        elif size_bytes < 1024 * 1024 * 1024:
            return f"{size_bytes / (1024 * 1024):.1f} MB"
        else:
            return f"{size_bytes / (1024 * 1024 * 1024):.2f} GB"

    print(f"  Total:     {fmt_size(total_size)}")
    print(f"  Data (npz): {fmt_size(npz_size)} ({npz_size/total_size*100:.1f}%)")
    print(f"  Overlays (png): {fmt_size(png_size)} ({png_size/total_size*100:.1f}%)")
    print(f"  Metadata (json): {fmt_size(json_size)} ({json_size/total_size*100:.1f}%)")
    if total_slices > 0:
        print(f"  Per slice: {fmt_size(total_size / total_slices)}")
    print()

    print("=" * 60)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Print statistics about processed VMR models")
    parser.add_argument("--output-dir", "-o", default="./output", help="Output directory path")
    args = parser.parse_args()

    print_stats(args.output_dir)
