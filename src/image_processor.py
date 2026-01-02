"""VTI image loading and intensity processing."""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class ImageVolume:
    """Container for 3D image volume data."""
    data: np.ndarray  # 3D array of intensity values
    spacing: Tuple[float, float, float]  # Voxel spacing in mm (x, y, z)
    origin: Tuple[float, float, float]  # Origin in physical coordinates
    dimensions: Tuple[int, int, int]  # Array dimensions (x, y, z)
    modality: str  # CT, MR, etc.
    intensity_range: Tuple[float, float]  # Min and max intensity values

    @property
    def bounds(self) -> Tuple[float, float, float, float, float, float]:
        """Get physical bounds (xmin, xmax, ymin, ymax, zmin, zmax)."""
        return (
            self.origin[0],
            self.origin[0] + (self.dimensions[0] - 1) * self.spacing[0],
            self.origin[1],
            self.origin[1] + (self.dimensions[1] - 1) * self.spacing[1],
            self.origin[2],
            self.origin[2] + (self.dimensions[2] - 1) * self.spacing[2],
        )

    def point_to_voxel(self, x: float, y: float, z: float) -> Tuple[float, float, float]:
        """Convert physical coordinates to voxel indices (continuous)."""
        return (
            (x - self.origin[0]) / self.spacing[0],
            (y - self.origin[1]) / self.spacing[1],
            (z - self.origin[2]) / self.spacing[2],
        )

    def is_point_inside(self, x: float, y: float, z: float, margin: float = 0.0) -> bool:
        """Check if a physical point is inside the volume bounds.

        Args:
            x, y, z: Physical coordinates
            margin: Extra margin in mm to require inside bounds

        Returns:
            True if point is inside bounds
        """
        bounds = self.bounds
        return (
            bounds[0] + margin <= x <= bounds[1] - margin and
            bounds[2] + margin <= y <= bounds[3] - margin and
            bounds[4] + margin <= z <= bounds[5] - margin
        )


class ImageProcessor:
    """Handles VTI image loading and intensity processing."""

    def __init__(
        self,
        ct_window_center: float = 300.0,
        ct_window_width: float = 600.0,
        mri_percentile_low: float = 1.0,
        mri_percentile_high: float = 99.0,
    ):
        """Initialize image processor.

        Args:
            ct_window_center: Center of CT HU window
            ct_window_width: Width of CT HU window
            mri_percentile_low: Lower percentile for MRI normalization
            mri_percentile_high: Upper percentile for MRI normalization
        """
        self.ct_window_center = ct_window_center
        self.ct_window_width = ct_window_width
        self.mri_percentile_low = mri_percentile_low
        self.mri_percentile_high = mri_percentile_high

    def load_vti(self, path: Path, modality: str = "") -> ImageVolume:
        """Load a VTI image file.

        Args:
            path: Path to VTI file
            modality: Image modality hint (CT, MR)

        Returns:
            ImageVolume object
        """
        import vtk
        from vtk.util.numpy_support import vtk_to_numpy

        reader = vtk.vtkXMLImageDataReader()
        reader.SetFileName(str(path))
        reader.Update()

        image = reader.GetOutput()

        # Get dimensions
        dims = image.GetDimensions()

        # Get spacing
        spacing = image.GetSpacing()

        # Get origin
        origin = image.GetOrigin()

        # Get scalar data
        scalars = image.GetPointData().GetScalars()
        data_flat = vtk_to_numpy(scalars)

        # Reshape to 3D array (VTK stores in Fortran order: x changes fastest)
        data = data_flat.reshape(dims[2], dims[1], dims[0]).transpose(2, 1, 0)

        # Detect modality from intensity range if not provided
        if not modality:
            min_val, max_val = data.min(), data.max()
            # CT typically has negative values (HU), MRI is typically positive
            if min_val < -500:
                modality = "CT"
            else:
                modality = "MR"
            logger.debug(f"Detected modality: {modality} (range: {min_val} to {max_val})")

        volume = ImageVolume(
            data=data.astype(np.float32),
            spacing=spacing,
            origin=origin,
            dimensions=dims,
            modality=modality.upper(),
            intensity_range=(float(data.min()), float(data.max())),
        )

        logger.info(
            f"Loaded image: {dims[0]}x{dims[1]}x{dims[2]}, "
            f"spacing: {spacing[0]:.4f}x{spacing[1]:.4f}x{spacing[2]:.4f} mm, "
            f"modality: {modality}"
        )

        return volume

    def apply_windowing(self, data: np.ndarray, modality: str) -> np.ndarray:
        """Apply intensity windowing/normalization.

        Args:
            data: Raw intensity values
            modality: Image modality (CT or MR)

        Returns:
            Normalized values in range [0, 1]
        """
        if "CT" in modality.upper():
            return self._apply_ct_window(data)
        else:
            return self._apply_mri_normalization(data)

    def _apply_ct_window(self, data: np.ndarray) -> np.ndarray:
        """Apply CT HU windowing.

        Args:
            data: HU values

        Returns:
            Windowed values in range [0, 1]
        """
        min_hu = self.ct_window_center - self.ct_window_width / 2
        max_hu = self.ct_window_center + self.ct_window_width / 2

        result = (data - min_hu) / (max_hu - min_hu)
        return np.clip(result, 0, 1)

    def _apply_mri_normalization(self, data: np.ndarray) -> np.ndarray:
        """Apply MRI percentile-based normalization.

        Args:
            data: MRI intensity values

        Returns:
            Normalized values in range [0, 1]
        """
        low = np.percentile(data, self.mri_percentile_low)
        high = np.percentile(data, self.mri_percentile_high)

        if high <= low:
            return np.zeros_like(data)

        result = (data - low) / (high - low)
        return np.clip(result, 0, 1)

    def sample_plane(
        self,
        volume: ImageVolume,
        center: np.ndarray,
        axis_u: np.ndarray,
        axis_v: np.ndarray,
        size_cm: float,
        size_px: int,
    ) -> Optional[np.ndarray]:
        """Sample a plane from the volume using trilinear interpolation.

        Args:
            volume: ImageVolume to sample from
            center: Center point of plane in physical coordinates (3,)
            axis_u: First axis direction (normalized) (3,)
            axis_v: Second axis direction (normalized) (3,)
            size_cm: Physical size of the plane in mm
            size_px: Pixel dimensions of output

        Returns:
            2D array of sampled values (size_px x size_px), or None if plane is outside volume
        """
        from scipy.ndimage import map_coordinates

        # Generate grid of physical coordinates on the plane
        half_size = size_cm / 2
        pixel_spacing = size_cm / size_px

        # Create output pixel coordinates
        u_coords = np.linspace(-half_size + pixel_spacing/2, half_size - pixel_spacing/2, size_px)
        v_coords = np.linspace(-half_size + pixel_spacing/2, half_size - pixel_spacing/2, size_px)

        # Create meshgrid
        uu, vv = np.meshgrid(u_coords, v_coords, indexing='xy')

        # Calculate physical coordinates for each pixel
        # shape: (size_px, size_px, 3)
        physical_coords = (
            center.reshape(1, 1, 3) +
            uu[:, :, np.newaxis] * axis_u.reshape(1, 1, 3) +
            vv[:, :, np.newaxis] * axis_v.reshape(1, 1, 3)
        )

        # Convert to voxel coordinates
        voxel_coords = np.zeros_like(physical_coords)
        voxel_coords[:, :, 0] = (physical_coords[:, :, 0] - volume.origin[0]) / volume.spacing[0]
        voxel_coords[:, :, 1] = (physical_coords[:, :, 1] - volume.origin[1]) / volume.spacing[1]
        voxel_coords[:, :, 2] = (physical_coords[:, :, 2] - volume.origin[2]) / volume.spacing[2]

        # Check if plane is inside volume bounds
        dims = volume.dimensions
        if (
            voxel_coords[:, :, 0].min() < 0 or voxel_coords[:, :, 0].max() >= dims[0] - 1 or
            voxel_coords[:, :, 1].min() < 0 or voxel_coords[:, :, 1].max() >= dims[1] - 1 or
            voxel_coords[:, :, 2].min() < 0 or voxel_coords[:, :, 2].max() >= dims[2] - 1
        ):
            return None

        # Reshape for map_coordinates: needs shape (3, N)
        coords_flat = voxel_coords.reshape(-1, 3).T

        # Sample using trilinear interpolation
        sampled_flat = map_coordinates(
            volume.data,
            coords_flat,
            order=1,  # Linear interpolation
            mode='constant',
            cval=volume.intensity_range[0],  # Use min value for out-of-bounds
        )

        # Reshape back to 2D
        sampled = sampled_flat.reshape(size_px, size_px)

        return sampled
