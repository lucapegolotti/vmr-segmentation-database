"""Output writing for images, masks, and metadata."""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PIL import Image

from .plane_extractor import ExtractedPlane

logger = logging.getLogger(__name__)


class VesselData:
    """Collects data for a single vessel before writing."""

    def __init__(self, vessel_name: str, model_name: str, modality: str):
        self.vessel_name = vessel_name
        self.model_name = model_name
        self.modality = modality
        self.images = []  # Raw float images
        self.masks = []  # Binary masks
        self.metadata = []  # Per-slice metadata

    def add_slice(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        plane: ExtractedPlane,
    ):
        """Add a slice to the vessel data."""
        self.images.append(image.astype(np.float32))
        self.masks.append((mask > 127).astype(np.uint8))
        self.metadata.append({
            "slice_index": plane.path_index,
            "rotation_angle_deg": plane.rotation_angle,
            "center_position": plane.center.tolist(),
            "tangent_vector": plane.tangent.tolist(),
            "axis_u": plane.axis_u.tolist(),
            "axis_v": plane.axis_v.tolist(),
        })

    def __len__(self):
        return len(self.images)


class OutputWriter:
    """Writes output images, masks, and metadata."""

    def __init__(
        self,
        output_dir: Path,
        generate_overlay: bool = True,
        overlay_color: List[int] = None,
        overlay_opacity: float = 0.8,
        image_size_px: int = 160,
        image_size_cm: float = 4.64,
    ):
        """Initialize output writer.

        Args:
            output_dir: Base output directory
            generate_overlay: Whether to generate overlay images
            overlay_color: RGB color for overlay [R, G, B]
            overlay_opacity: Opacity of overlay (0.0 - 1.0)
            image_size_px: Image dimensions in pixels
            image_size_cm: Physical size in cm (VMR uses cm)
        """
        self.output_dir = Path(output_dir)
        self.generate_overlay = generate_overlay
        self.overlay_color = overlay_color if overlay_color else [255, 0, 0]
        self.overlay_opacity = overlay_opacity
        self.image_size_px = image_size_px
        self.image_size_cm = image_size_cm

        # Track vessel data being collected
        self._vessel_data: Dict[str, VesselData] = {}

    def _ensure_dir(self, path: Path) -> None:
        """Ensure a directory exists."""
        path.mkdir(parents=True, exist_ok=True)

    def _get_model_dir(self, model_name: str) -> Path:
        """Get the output directory for a model."""
        return self.output_dir / model_name

    def _get_vessel_dir(self, model_name: str, vessel_name: str) -> Path:
        """Get the output directory for a vessel."""
        return self._get_model_dir(model_name) / vessel_name

    def _format_slice_name(self, slice_index: int, rotation_angle: float) -> str:
        """Format the slice name component."""
        if abs(rotation_angle) < 1e-6:
            return f"{slice_index:04d}"
        else:
            return f"{slice_index:04d}_rot{int(rotation_angle):03d}"

    def _get_vessel_key(self, model_name: str, vessel_name: str) -> str:
        """Get unique key for a vessel."""
        return f"{model_name}/{vessel_name}"

    def start_vessel(self, model_name: str, vessel_name: str, modality: str):
        """Start collecting data for a new vessel."""
        key = self._get_vessel_key(model_name, vessel_name)
        self._vessel_data[key] = VesselData(vessel_name, model_name, modality)

    def add_plane(
        self,
        plane: ExtractedPlane,
        mask: np.ndarray,
        model_name: str,
    ):
        """Add a plane to the current vessel's data.

        Args:
            plane: ExtractedPlane with image data
            mask: Binary mask array
            model_name: Name of the model
        """
        key = self._get_vessel_key(model_name, plane.vessel_name)
        if key not in self._vessel_data:
            raise ValueError(f"Vessel {key} not started. Call start_vessel first.")

        vessel_data = self._vessel_data[key]
        vessel_data.add_slice(plane.image, mask, plane)

        # Write overlay if enabled
        if self.generate_overlay:
            self._write_overlay(
                plane.image,
                mask,
                model_name,
                plane.vessel_name,
                plane.path_index,
                plane.rotation_angle,
            )

    def finish_vessel(self, model_name: str, vessel_name: str) -> Dict[str, Path]:
        """Finish collecting and write vessel data to disk.

        Args:
            model_name: Name of the model
            vessel_name: Name of the vessel

        Returns:
            Dictionary with paths to written files
        """
        key = self._get_vessel_key(model_name, vessel_name)
        if key not in self._vessel_data:
            return {}

        vessel_data = self._vessel_data.pop(key)

        if len(vessel_data) == 0:
            return {}

        vessel_dir = self._get_vessel_dir(model_name, vessel_name)
        self._ensure_dir(vessel_dir)

        paths = {}

        # Stack arrays
        images_array = np.stack(vessel_data.images, axis=0)  # Shape: (N, H, W)
        masks_array = np.stack(vessel_data.masks, axis=0)  # Shape: (N, H, W)

        # Save as compressed NPZ with float16 for images (significant size reduction)
        # Metadata is saved as JSON sidecar since NPZ doesn't handle dicts well
        data_path = vessel_dir / "data.npz"
        np.savez_compressed(
            data_path,
            images=images_array.astype(np.float16),  # float16 saves ~50% with negligible precision loss
            masks=np.packbits(masks_array, axis=-1),  # bit-pack binary masks
            masks_shape=masks_array.shape,  # store original shape for unpacking
        )
        paths["data"] = data_path

        # Save metadata as JSON (more readable and flexible than pickle)
        metadata_path = vessel_dir / "metadata.json"
        metadata = {
            "model_name": model_name,
            "vessel_name": vessel_name,
            "modality": vessel_data.modality,
            "image_size_px": self.image_size_px,
            "physical_size_cm": self.image_size_cm,
            "pixel_spacing_cm": self.image_size_cm / self.image_size_px,
            "num_slices": len(vessel_data),
            "slices": vessel_data.metadata,
            "generated_at": datetime.utcnow().isoformat() + "Z",
        }
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        paths["metadata"] = metadata_path

        logger.debug(f"Wrote data: {data_path} ({len(vessel_data)} slices)")

        return paths

    def _write_overlay(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        model_name: str,
        vessel_name: str,
        slice_index: int,
        rotation_angle: float = 0.0,
    ) -> Path:
        """Write an overlay image (mask overlaid on image) to disk.

        Args:
            image: 2D array of raw intensity values
            mask: 2D binary array (0/255)
            model_name: Name of the model
            vessel_name: Name of the vessel
            slice_index: Index along the path
            rotation_angle: Rotation angle in degrees

        Returns:
            Path to written file
        """
        vessel_dir = self._get_vessel_dir(model_name, vessel_name)
        self._ensure_dir(vessel_dir)

        slice_name = self._format_slice_name(slice_index, rotation_angle)
        filename = f"overlay_{slice_name}.png"
        filepath = vessel_dir / filename

        # Normalize image to 0-255 for display (per-image normalization)
        img_min = np.min(image)
        img_max = np.max(image)
        if img_max > img_min:
            image_norm = (image - img_min) / (img_max - img_min)
        else:
            image_norm = np.zeros_like(image)

        image_uint8 = (np.clip(image_norm, 0, 1) * 255).astype(np.uint8)
        image_rgb = np.stack([image_uint8, image_uint8, image_uint8], axis=-1)

        # Create colored mask overlay
        mask_binary = mask > 127
        overlay_color = np.array(self.overlay_color, dtype=np.uint8)

        # Blend: result = image * (1 - alpha) + color * alpha, only where mask is True
        alpha = self.overlay_opacity
        for c in range(3):
            image_rgb[:, :, c] = np.where(
                mask_binary,
                (image_uint8 * (1 - alpha) + overlay_color[c] * alpha).astype(np.uint8),
                image_rgb[:, :, c]
            )

        # Save as RGB PNG
        img = Image.fromarray(image_rgb, mode='RGB')
        img.save(filepath)

        logger.debug(f"Wrote overlay: {filepath}")
        return filepath

    def write_model_summary(
        self,
        model_name: str,
        stats: Dict,
    ) -> Path:
        """Write a summary file for a model.

        Args:
            model_name: Name of the model
            stats: Dictionary of statistics

        Returns:
            Path to written file
        """
        model_dir = self._get_model_dir(model_name)
        self._ensure_dir(model_dir)

        filepath = model_dir / "summary.json"

        summary = {
            "model_name": model_name,
            "generated_at": datetime.utcnow().isoformat() + "Z",
            **stats,
        }

        with open(filepath, 'w') as f:
            json.dump(summary, f, indent=2)

        logger.info(f"Wrote model summary: {filepath}")
        return filepath

    def write_database_manifest(
        self,
        models_processed: List[str],
        total_images: int,
        config_summary: Dict,
    ) -> Path:
        """Write a manifest file for the entire database.

        Args:
            models_processed: List of model names
            total_images: Total number of images generated
            config_summary: Summary of configuration used

        Returns:
            Path to written file
        """
        self._ensure_dir(self.output_dir)

        filepath = self.output_dir / "manifest.json"

        manifest = {
            "generated_at": datetime.utcnow().isoformat() + "Z",
            "num_models": len(models_processed),
            "total_images": total_images,
            "models": models_processed,
            "config": config_summary,
        }

        with open(filepath, 'w') as f:
            json.dump(manifest, f, indent=2)

        logger.info(f"Wrote database manifest: {filepath}")
        return filepath
