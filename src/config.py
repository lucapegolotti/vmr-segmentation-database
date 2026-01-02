"""Configuration for VMR segmentation database generation."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional
import yaml


@dataclass
class Config:
    """Configuration for database generation.

    IMPORTANT: VMR uses centimeters as the coordinate unit, not millimeters!
    The image_size_cm parameter is actually in cm despite the name.

    Attributes:
        # Image generation
        image_size_cm: Physical size of extracted square planes in cm (NOT mm!)
                       Use 2.0 for 20mm planes, 3.0 for 30mm planes, etc.
        image_size_px: Output image resolution in pixels
        num_slices_per_path: Number of evenly-spaced slices per vessel path
        rotation_angles: List of rotation angles (degrees) around vessel axis for augmentation

        # HU/Intensity windowing (for CT)
        ct_window_center: Center of CT HU window
        ct_window_width: Width of CT HU window

        # MRI normalization
        mri_percentile_low: Lower percentile for MRI normalization
        mri_percentile_high: Upper percentile for MRI normalization

        # Processing options
        process_all_vessels: Process all vessels/branches (vs main only)
        skip_boundary_slices: Skip slices where plane extends outside image volume

        # Filtering
        species: Filter by species (None = all)
        anatomy: Filter by anatomy (None = all)
        modalities: List of modalities to include
        max_models: Maximum number of models to process (None = all)

        # Output
        output_dir: Base output directory

        # Paths
        pyvmr_path: Path to pyvmr repository
        temp_dir: Temporary directory for downloads
    """
    # Image generation
    # NOTE: VMR uses cm, so 2.0 = 20mm plane size
    image_size_cm: float = 2.0  # Actually in cm! 2.0 cm = 20mm
    image_size_px: int = 128
    sampling_distance: float = 0.1  # Distance between slices in cm (0.1 cm = 1mm)
    rotation_angles: List[float] = field(default_factory=lambda: [0.0])

    # HU/Intensity windowing (for CT)
    ct_window_center: float = 300.0
    ct_window_width: float = 600.0

    # MRI normalization
    mri_percentile_low: float = 1.0
    mri_percentile_high: float = 99.0

    # Processing options
    process_all_vessels: bool = True
    skip_boundary_slices: bool = True

    # Filtering
    species: Optional[str] = None
    anatomy: Optional[str] = None
    modalities: List[str] = field(default_factory=lambda: ["CT", "MR"])
    max_models: Optional[int] = None

    # Mask generation
    mask_source: str = "surface"  # "surface" (from VTP mesh) or "contour" (from .ctgr files)

    # Output
    output_dir: str = "./output"
    generate_overlay: bool = True  # Generate image with mask overlay
    overlay_color: List[int] = field(default_factory=lambda: [255, 0, 0])  # RGB color for overlay
    overlay_opacity: float = 0.8  # Opacity of overlay (0.0 - 1.0)
    min_mask_fill_ratio: float = 0.01  # Minimum mask fill ratio (0.0-1.0), slices below this are skipped
    max_aspect_ratio: float = 2.0  # Maximum aspect ratio (major/minor axis), filters elongated shapes
    min_convexity: float = 0.85  # Minimum convexity (area/convex_hull_area), filters irregular shapes

    # Paths
    pyvmr_path: str = "/Users/luca/repositories/pyvmr"
    temp_dir: str = "./temp"

    def __post_init__(self):
        """Validate configuration after initialization."""
        if self.image_size_cm <= 0:
            raise ValueError("image_size_cm must be positive")
        if self.image_size_px <= 0:
            raise ValueError("image_size_px must be positive")
        if self.sampling_distance <= 0:
            raise ValueError("sampling_distance must be positive")
        if self.ct_window_width <= 0:
            raise ValueError("ct_window_width must be positive")
        if not (0 <= self.mri_percentile_low < self.mri_percentile_high <= 100):
            raise ValueError("MRI percentiles must satisfy 0 <= low < high <= 100")
        if self.mask_source not in ("surface", "contour"):
            raise ValueError("mask_source must be 'surface' or 'contour'")

    @property
    def pixel_spacing_mm(self) -> float:
        """Calculate pixel spacing in mm."""
        return self.image_size_cm / self.image_size_px

    @classmethod
    def from_yaml(cls, path: str) -> "Config":
        """Load configuration from YAML file."""
        with open(path, "r") as f:
            data = yaml.safe_load(f)
        return cls(**data)

    def to_yaml(self, path: str) -> None:
        """Save configuration to YAML file."""
        data = {
            "image_size_cm": self.image_size_cm,
            "image_size_px": self.image_size_px,
            "sampling_distance": self.sampling_distance,
            "rotation_angles": self.rotation_angles,
            "ct_window_center": self.ct_window_center,
            "ct_window_width": self.ct_window_width,
            "mri_percentile_low": self.mri_percentile_low,
            "mri_percentile_high": self.mri_percentile_high,
            "process_all_vessels": self.process_all_vessels,
            "skip_boundary_slices": self.skip_boundary_slices,
            "species": self.species,
            "anatomy": self.anatomy,
            "modalities": self.modalities,
            "max_models": self.max_models,
            "mask_source": self.mask_source,
            "output_dir": self.output_dir,
            "generate_overlay": self.generate_overlay,
            "overlay_color": self.overlay_color,
            "overlay_opacity": self.overlay_opacity,
            "min_mask_fill_ratio": self.min_mask_fill_ratio,
            "max_aspect_ratio": self.max_aspect_ratio,
            "min_convexity": self.min_convexity,
            "pyvmr_path": self.pyvmr_path,
            "temp_dir": self.temp_dir,
        }
        with open(path, "w") as f:
            yaml.dump(data, f, default_flow_style=False, sort_keys=False)

    def get_output_path(self) -> Path:
        """Get output directory as Path object."""
        return Path(self.output_dir)

    def get_temp_path(self) -> Path:
        """Get temp directory as Path object."""
        return Path(self.temp_dir)
