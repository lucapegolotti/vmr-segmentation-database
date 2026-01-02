"""Plane extraction from 3D volumes along vessel paths."""

import logging
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from .centerline import PathPoint, VesselPath
from .image_processor import ImageProcessor, ImageVolume

logger = logging.getLogger(__name__)


@dataclass
class ExtractedPlane:
    """A 2D plane extracted from the volume."""
    image: np.ndarray  # 2D array of raw intensity values
    center: np.ndarray  # Center point in physical coordinates
    tangent: np.ndarray  # Tangent vector (normal to plane)
    axis_u: np.ndarray  # First in-plane axis
    axis_v: np.ndarray  # Second in-plane axis
    rotation_angle: float  # Rotation angle around tangent (degrees)
    path_index: int  # Index along the path
    vessel_name: str  # Name of the vessel


class PlaneExtractor:
    """Extracts 2D planes from 3D volumes along vessel paths."""

    def __init__(
        self,
        image_processor: ImageProcessor,
        image_size_cm: float = 20.0,
        image_size_px: int = 128,
        rotation_angles: List[float] = None,
        skip_boundary_slices: bool = True,
    ):
        """Initialize plane extractor.

        Args:
            image_processor: ImageProcessor instance for volume sampling
            image_size_cm: Physical size of extracted planes in mm
            image_size_px: Pixel dimensions of output images
            rotation_angles: List of rotation angles (degrees) for augmentation
            skip_boundary_slices: Skip slices that extend outside volume bounds
        """
        self.image_processor = image_processor
        self.image_size_cm = image_size_cm
        self.image_size_px = image_size_px
        self.rotation_angles = rotation_angles if rotation_angles else [0.0]
        self.skip_boundary_slices = skip_boundary_slices

    def _rotate_axes(
        self,
        axis_u: np.ndarray,
        axis_v: np.ndarray,
        tangent: np.ndarray,
        angle_deg: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Rotate in-plane axes around the tangent vector.

        Args:
            axis_u: First in-plane axis
            axis_v: Second in-plane axis
            tangent: Rotation axis (tangent to path)
            angle_deg: Rotation angle in degrees

        Returns:
            Rotated (axis_u, axis_v) tuple
        """
        if abs(angle_deg) < 1e-6:
            return axis_u, axis_v

        angle_rad = np.radians(angle_deg)
        cos_a = np.cos(angle_rad)
        sin_a = np.sin(angle_rad)

        # Rodrigues' rotation formula
        def rotate_vector(v: np.ndarray) -> np.ndarray:
            return (
                v * cos_a +
                np.cross(tangent, v) * sin_a +
                tangent * np.dot(tangent, v) * (1 - cos_a)
            )

        return rotate_vector(axis_u), rotate_vector(axis_v)

    def extract_planes_from_path(
        self,
        volume: ImageVolume,
        path: VesselPath,
        num_slices: int = None,
        sampling_distance: float = None,
    ) -> List[ExtractedPlane]:
        """Extract planes along a vessel path.

        Args:
            volume: Image volume to sample from
            path: Vessel path to follow
            num_slices: Number of slices to extract (ignored if sampling_distance is set)
            sampling_distance: Distance between slices (same units as volume coordinates)

        Returns:
            List of ExtractedPlane objects
        """
        extracted = []

        # Get sample points along path
        if sampling_distance is not None and sampling_distance > 0:
            sample_points = path.get_points_by_distance(sampling_distance)
        elif num_slices is not None and num_slices > 0:
            sample_points = path.get_evenly_spaced_points(num_slices)
        else:
            logger.warning("No sampling method specified, using all path points")
            sample_points = path.points

        for idx, point in enumerate(sample_points):
            # For each rotation angle
            for angle in self.rotation_angles:
                # Get base axes (normal and binormal define the plane)
                axis_u = point.normal.copy()
                axis_v = point.binormal.copy()

                # Apply rotation if needed
                if abs(angle) > 1e-6:
                    axis_u, axis_v = self._rotate_axes(
                        axis_u, axis_v, point.tangent, angle
                    )

                # Sample the plane
                plane_data = self.image_processor.sample_plane(
                    volume=volume,
                    center=point.position,
                    axis_u=axis_u,
                    axis_v=axis_v,
                    size_cm=self.image_size_cm,
                    size_px=self.image_size_px,
                )

                if plane_data is None:
                    if self.skip_boundary_slices:
                        logger.debug(
                            f"Skipping slice {idx} at angle {angle}° "
                            f"(outside volume bounds)"
                        )
                        continue
                    else:
                        # This shouldn't happen with current implementation
                        # but keeping for safety
                        continue

                # Store raw intensity values (no normalization)
                extracted.append(ExtractedPlane(
                    image=plane_data,
                    center=point.position.copy(),
                    tangent=point.tangent.copy(),
                    axis_u=axis_u,
                    axis_v=axis_v,
                    rotation_angle=angle,
                    path_index=idx,
                    vessel_name=path.name,
                ))

        logger.debug(
            f"Extracted {len(extracted)} planes from path '{path.name}' "
            f"({len(sample_points)} sample points)"
        )

        return extracted

    def extract_all_planes(
        self,
        volume: ImageVolume,
        paths: List[VesselPath],
        num_slices_per_path: int,
    ) -> List[ExtractedPlane]:
        """Extract planes from all vessel paths.

        Args:
            volume: Image volume to sample from
            paths: List of vessel paths
            num_slices_per_path: Number of slices per path

        Returns:
            List of all extracted planes
        """
        all_planes = []

        for path in paths:
            planes = self.extract_planes_from_path(
                volume, path, num_slices_per_path
            )
            all_planes.extend(planes)

        logger.info(
            f"Extracted {len(all_planes)} total planes from "
            f"{len(paths)} paths"
        )

        return all_planes
