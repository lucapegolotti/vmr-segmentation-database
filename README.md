# VMR Segmentation Database Generator

Generate a database of 2D medical images for blood vessel segmentation training using data from the Vascular Model Repository (VMR).

## Features

- Downloads models from VMR one at a time (memory efficient)
- Extracts orthogonal planes along vessel centerlines/paths
- Generates binary segmentation masks from surface meshes
- Supports both CT and MRI modalities
- Configurable plane size, resolution, and augmentation
- Outputs PNG images with JSON metadata

## Requirements

- Python 3.9+
- VTK 9.0+
- NumPy, SciPy, Pillow, PyYAML
- pyvmr (local installation)

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Basic Usage

```bash
python -m src.main --config config.yaml
```

### CLI Options

```bash
python -m src.main \
    --output ./my_database \
    --max-models 10 \
    --anatomy Aorta \
    --num-slices 50 \
    --image-size-px 128 \
    --image-size-mm 2.0 \
    --rotation-angles "0,45,90,135"
```

### Configuration

Edit `config.yaml` to customize:

```yaml
# IMPORTANT: VMR uses centimeters as coordinates!
image_size_cm: 2.0           # Physical size (2.0 cm = 20 mm)
image_size_px: 128           # Output resolution
num_slices_per_path: 50      # Slices per vessel
rotation_angles: [0.0]       # Augmentation angles

# CT windowing
ct_window_center: 300.0
ct_window_width: 600.0

# Filters
anatomy: null                # Aorta, Coronary, etc.
species: null                # Human, Animal
max_models: null             # Limit number of models
```

## Output Structure

```
output/
├── manifest.json           # Database summary
└── {model_name}/
    ├── summary.json        # Model statistics
    └── {vessel_name}/
        ├── image_0000.png  # CT/MRI slice
        ├── image_0000.json # Metadata
        ├── mask_0000.png   # Binary segmentation
        └── ...
```

## Important Notes

1. **VMR uses centimeters**: All physical coordinates in VMR data are in cm, not mm. Set `image_size_cm: 2.0` for 20mm planes.

2. **Network required**: The script downloads models from vascularmodel.com.

3. **Disk space**: Each model is downloaded, processed, then deleted. Only output images are retained.

4. **VTK dependency**: Required for reading VTI images and VTP surfaces.

## License

This tool is for research purposes. VMR data has its own licensing terms - see https://vascularmodel.com for details.
