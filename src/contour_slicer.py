"""Contour-based mask generation from .ctgr segmentation files."""

import logging
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PIL import Image, ImageDraw

logger = logging.getLogger(__name__)


@dataclass
class ContourData:
    """A single contour from a .ctgr file."""
    contour_id: int
    path_point_id: int
    center: np.ndarray  # path_point pos (3,)
    tangent: np.ndarray  # path_point tangent (3,)
    rotation: np.ndarray  # path_point rotation/normal (3,)
    contour_points: np.ndarray  # Nx3 array of 3D contour points


@dataclass
class ContourGroup:
    """A group of contours for a single vessel."""
    vessel_name: str
    path_id: int
    contours: List[ContourData] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.contours)


class ContourSlicer:
    """Generate masks from .ctgr contour files."""

    def __init__(
        self,
        image_size_cm: float,
        image_size_px: int,
    ):
        """Initialize contour slicer.

        Args:
            image_size_cm: Physical size of output mask in mm (actually cm for VMR)
            image_size_px: Pixel dimensions of output mask
        """
        self.image_size_cm = image_size_cm
        self.image_size_px = image_size_px
        self.contour_groups: Dict[str, ContourGroup] = {}

    def load_contour_file(self, ctgr_path: Path) -> Optional[ContourGroup]:
        """Load a single .ctgr contour group file.

        Args:
            ctgr_path: Path to .ctgr file

        Returns:
            ContourGroup object or None if loading fails
        """
        try:
            # Read and parse XML
            with open(ctgr_path, 'r') as f:
                content = f.read()

            # Handle multiple root elements (similar to .pth files)
            if content.startswith('<?xml'):
                end_decl = content.find('?>')
                if end_decl != -1:
                    content = content[end_decl + 2:].strip()

            # Remove format declaration if present
            if '<format' in content:
                format_end = content.find('/>')
                if format_end != -1:
                    content = content[format_end + 2:].strip()

            # Wrap in root element
            wrapped = f"<root>{content}</root>"
            root = ET.fromstring(wrapped)

            # Find contourgroup element
            cg_elem = root.find(".//contourgroup")
            if cg_elem is None:
                logger.warning(f"No contourgroup found in {ctgr_path}")
                return None

            vessel_name = cg_elem.get("path_name", ctgr_path.stem)
            path_id = int(cg_elem.get("path_id", 0))

            contour_group = ContourGroup(
                vessel_name=vessel_name,
                path_id=path_id,
            )

            # Find all contours in timestep 0 (static data)
            timestep = cg_elem.find(".//timestep[@id='0']")
            if timestep is None:
                timestep = cg_elem.find(".//timestep")
            if timestep is None:
                logger.warning(f"No timestep found in {ctgr_path}")
                return None

            for contour_elem in timestep.findall("contour"):
                contour_data = self._parse_contour(contour_elem)
                if contour_data is not None:
                    contour_group.contours.append(contour_data)

            if not contour_group.contours:
                logger.warning(f"No valid contours in {ctgr_path}")
                return None

            # Store in dictionary by vessel name
            self.contour_groups[vessel_name] = contour_group

            logger.debug(
                f"Loaded contour group '{vessel_name}' with "
                f"{len(contour_group)} contours"
            )

            return contour_group

        except Exception as e:
            logger.error(f"Error loading contour file {ctgr_path}: {e}")
            return None

    def _parse_contour(self, contour_elem: ET.Element) -> Optional[ContourData]:
        """Parse a single contour element.

        Args:
            contour_elem: XML element for a contour

        Returns:
            ContourData object or None if parsing fails
        """
        try:
            contour_id = int(contour_elem.get("id", 0))

            # Get path point data
            path_point = contour_elem.find("path_point")
            if path_point is None:
                logger.debug(f"No path_point in contour {contour_id}")
                return None

            path_point_id = int(path_point.get("id", 0))

            # Parse position
            pos_elem = path_point.find("pos")
            if pos_elem is None:
                return None
            center = np.array([
                float(pos_elem.get("x")),
                float(pos_elem.get("y")),
                float(pos_elem.get("z")),
            ])

            # Parse tangent
            tangent_elem = path_point.find("tangent")
            if tangent_elem is None:
                return None
            tangent = np.array([
                float(tangent_elem.get("x")),
                float(tangent_elem.get("y")),
                float(tangent_elem.get("z")),
            ])
            tangent = tangent / (np.linalg.norm(tangent) + 1e-10)

            # Parse rotation (normal vector)
            rotation_elem = path_point.find("rotation")
            if rotation_elem is None:
                return None
            rotation = np.array([
                float(rotation_elem.get("x")),
                float(rotation_elem.get("y")),
                float(rotation_elem.get("z")),
            ])
            rotation = rotation / (np.linalg.norm(rotation) + 1e-10)

            # Parse contour points
            contour_points_elem = contour_elem.find("contour_points")
            if contour_points_elem is None:
                return None

            points = []
            for pt in contour_points_elem.findall("point"):
                points.append([
                    float(pt.get("x")),
                    float(pt.get("y")),
                    float(pt.get("z")),
                ])

            if len(points) < 3:
                logger.debug(f"Contour {contour_id} has fewer than 3 points")
                return None

            contour_points = np.array(points)

            return ContourData(
                contour_id=contour_id,
                path_point_id=path_point_id,
                center=center,
                tangent=tangent,
                rotation=rotation,
                contour_points=contour_points,
            )

        except Exception as e:
            logger.error(f"Error parsing contour: {e}")
            return None

    def load_all_contours(self, ctgr_files: List[Path]) -> Dict[str, ContourGroup]:
        """Load all contour files.

        Args:
            ctgr_files: List of paths to .ctgr files

        Returns:
            Dictionary mapping vessel names to ContourGroup objects
        """
        for ctgr_path in ctgr_files:
            self.load_contour_file(ctgr_path)

        logger.info(f"Loaded {len(self.contour_groups)} contour groups")
        return self.contour_groups

    def get_contour_group(self, vessel_name: str) -> Optional[ContourGroup]:
        """Get contour group by vessel name.

        Args:
            vessel_name: Name of the vessel

        Returns:
            ContourGroup or None if not found
        """
        return self.contour_groups.get(vessel_name)

    def generate_mask_from_contour(self, contour: ContourData) -> np.ndarray:
        """Generate a binary mask from a contour.

        Projects the 3D contour points onto the 2D plane defined by the
        contour's path_point, then rasterizes the polygon.

        Args:
            contour: ContourData object

        Returns:
            Binary mask as numpy array (0 or 255)
        """
        # Build local coordinate system from contour's path point
        # The rotation vector is the normal to the plane
        # We need axis_u and axis_v that span the plane
        tangent = contour.tangent
        rotation = contour.rotation  # This is the normal vector in .ctgr

        # axis_u is the rotation vector (normal from the path)
        axis_u = rotation.copy()

        # Ensure axis_u is perpendicular to tangent
        axis_u = axis_u - np.dot(axis_u, tangent) * tangent
        axis_u_norm = np.linalg.norm(axis_u)
        if axis_u_norm < 1e-10:
            # Fallback: compute from tangent
            axis_u = self._compute_perpendicular(tangent)
        else:
            axis_u = axis_u / axis_u_norm

        # axis_v is perpendicular to both tangent and axis_u
        axis_v = np.cross(tangent, axis_u)
        axis_v = axis_v / (np.linalg.norm(axis_v) + 1e-10)

        # Project 3D contour points to 2D plane coordinates
        points_2d = []
        for pt in contour.contour_points:
            relative = pt - contour.center
            u = np.dot(relative, axis_u)
            v = np.dot(relative, axis_v)
            points_2d.append([u, v])

        points_2d = np.array(points_2d)

        # Rasterize the contour to a binary mask
        mask = self._rasterize_contour(points_2d)

        return mask

    def _compute_perpendicular(self, tangent: np.ndarray) -> np.ndarray:
        """Compute a vector perpendicular to the tangent.

        Args:
            tangent: Normalized tangent vector

        Returns:
            Normalized perpendicular vector
        """
        ref_vectors = [
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
            np.array([0.0, 0.0, 1.0]),
        ]

        # Find reference least parallel to tangent
        best_ref = ref_vectors[0]
        min_dot = abs(np.dot(tangent, ref_vectors[0]))

        for ref in ref_vectors[1:]:
            dot = abs(np.dot(tangent, ref))
            if dot < min_dot:
                min_dot = dot
                best_ref = ref

        perp = np.cross(tangent, best_ref)
        return perp / (np.linalg.norm(perp) + 1e-10)

    def _rasterize_contour(self, points_2d: np.ndarray) -> np.ndarray:
        """Rasterize a 2D contour to a binary mask.

        Args:
            points_2d: Nx2 array of 2D points in physical coordinates

        Returns:
            Binary mask (0 or 255)
        """
        half_size = self.image_size_cm / 2
        scale = self.image_size_px / self.image_size_cm

        # Create image
        img = Image.new('L', (self.image_size_px, self.image_size_px), 0)
        draw = ImageDraw.Draw(img)

        # Convert physical coordinates to pixel coordinates
        # Physical: (-half_size, -half_size) to (half_size, half_size)
        # Pixel: (0, 0) to (image_size_px, image_size_px)
        pixel_coords = []
        for pt in points_2d:
            px = int((pt[0] + half_size) * scale)
            py = int((pt[1] + half_size) * scale)
            # Clamp to valid range
            px = max(0, min(self.image_size_px - 1, px))
            py = max(0, min(self.image_size_px - 1, py))
            pixel_coords.append((px, py))

        if len(pixel_coords) >= 3:
            draw.polygon(pixel_coords, fill=255)

        return np.array(img)

    def get_plane_axes(
        self,
        contour: ContourData,
    ) -> tuple:
        """Get the plane axes for a contour's coordinate system.

        Returns the same axis_u and axis_v used in mask generation,
        useful for extracting the corresponding image plane.

        Args:
            contour: ContourData object

        Returns:
            Tuple of (axis_u, axis_v) as numpy arrays
        """
        tangent = contour.tangent
        rotation = contour.rotation

        axis_u = rotation.copy()
        axis_u = axis_u - np.dot(axis_u, tangent) * tangent
        axis_u_norm = np.linalg.norm(axis_u)
        if axis_u_norm < 1e-10:
            axis_u = self._compute_perpendicular(tangent)
        else:
            axis_u = axis_u / axis_u_norm

        axis_v = np.cross(tangent, axis_u)
        axis_v = axis_v / (np.linalg.norm(axis_v) + 1e-10)

        return axis_u, axis_v
