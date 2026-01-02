"""Surface slicing for generating segmentation masks."""

import logging
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from .plane_extractor import ExtractedPlane

logger = logging.getLogger(__name__)


class SurfaceSlicer:
    """Slices VTP surfaces with planes to create segmentation masks."""

    def __init__(self, image_size_cm: float, image_size_px: int):
        """Initialize surface slicer.

        Args:
            image_size_cm: Physical size of the output mask in mm
            image_size_px: Pixel dimensions of output mask
        """
        self.image_size_cm = image_size_cm
        self.image_size_px = image_size_px
        self._surface = None
        self._surface_path = None

    def load_surface(self, path: Path) -> bool:
        """Load a VTP surface file.

        Args:
            path: Path to VTP file

        Returns:
            True if successful
        """
        import vtk

        try:
            reader = vtk.vtkXMLPolyDataReader()
            reader.SetFileName(str(path))
            reader.Update()

            self._surface = reader.GetOutput()
            self._surface_path = path

            n_points = self._surface.GetNumberOfPoints()
            n_cells = self._surface.GetNumberOfCells()
            logger.info(f"Loaded surface with {n_points} points, {n_cells} cells")

            return True

        except Exception as e:
            logger.error(f"Error loading surface {path}: {e}")
            return False

    def slice_plane(self, plane: ExtractedPlane) -> np.ndarray:
        """Slice the surface with a plane and create a binary mask.

        Args:
            plane: ExtractedPlane with center and orientation

        Returns:
            Binary mask (0/255) as uint8 array
        """
        import vtk
        from vtk.util.numpy_support import vtk_to_numpy

        if self._surface is None:
            logger.error("No surface loaded")
            return np.zeros((self.image_size_px, self.image_size_px), dtype=np.uint8)

        # Create VTK plane
        vtk_plane = vtk.vtkPlane()
        vtk_plane.SetOrigin(plane.center[0], plane.center[1], plane.center[2])
        vtk_plane.SetNormal(plane.tangent[0], plane.tangent[1], plane.tangent[2])

        # Cut the surface with the plane
        cutter = vtk.vtkCutter()
        cutter.SetCutFunction(vtk_plane)
        cutter.SetInputData(self._surface)
        cutter.Update()

        contours = cutter.GetOutput()

        if contours.GetNumberOfPoints() == 0:
            logger.debug("No intersection with surface")
            return np.zeros((self.image_size_px, self.image_size_px), dtype=np.uint8)

        # Get the contour points
        points_vtk = contours.GetPoints()
        if points_vtk is None:
            return np.zeros((self.image_size_px, self.image_size_px), dtype=np.uint8)

        points_3d = vtk_to_numpy(points_vtk.GetData())

        # Project points onto the 2D plane
        points_2d = self._project_to_plane(points_3d, plane)

        # Get connectivity (lines)
        lines = contours.GetLines()
        if lines is None or lines.GetNumberOfCells() == 0:
            return np.zeros((self.image_size_px, self.image_size_px), dtype=np.uint8)

        # Extract line connectivity
        contour_segments = self._extract_contour_segments(lines, points_2d)

        # Filter out contours that are entirely outside the image bounds
        half_size = self.image_size_cm / 2
        valid_segments = []
        for seg in contour_segments:
            # Check if any part of the contour is within bounds
            in_bounds_u = (seg[:, 0] >= -half_size) & (seg[:, 0] <= half_size)
            in_bounds_v = (seg[:, 1] >= -half_size) & (seg[:, 1] <= half_size)
            if np.any(in_bounds_u & in_bounds_v):
                valid_segments.append(seg)

        logger.debug(f"Extracted {len(contour_segments)} contour segments, {len(valid_segments)} within bounds")

        # Filter to only keep the contour containing the centerline point (plane center)
        # This ensures we only mask the vessel we're tracking, not adjacent vessels
        center_contours = self._filter_contour_containing_center(valid_segments)
        if center_contours:
            valid_segments = center_contours
            logger.debug(f"Filtered to contour containing center point")
        else:
            logger.debug(f"No contour contains center point, using all {len(valid_segments)} segments")

        for i, seg in enumerate(valid_segments):
            logger.debug(f"  Segment {i}: {len(seg)} points, bounds u=[{seg[:,0].min():.3f}, {seg[:,0].max():.3f}], v=[{seg[:,1].min():.3f}, {seg[:,1].max():.3f}]")

        # Rasterize contours to mask
        mask = self._rasterize_contours(valid_segments)

        # Warn if mask is mostly empty (less than 1% filled)
        fill_ratio = np.sum(mask > 0) / mask.size
        if fill_ratio < 0.01 and len(valid_segments) > 0:
            logger.debug(f"Mask has low fill ratio: {fill_ratio:.4f}")

        return mask

    def _project_to_plane(
        self,
        points_3d: np.ndarray,
        plane: ExtractedPlane,
    ) -> np.ndarray:
        """Project 3D points onto the 2D plane coordinate system.

        Args:
            points_3d: Nx3 array of 3D points
            plane: ExtractedPlane with coordinate system

        Returns:
            Nx2 array of 2D coordinates in plane
        """
        # Translate to plane center
        relative = points_3d - plane.center

        # Project onto plane axes
        u_coords = np.dot(relative, plane.axis_u)
        v_coords = np.dot(relative, plane.axis_v)

        return np.column_stack([u_coords, v_coords])

    def _extract_contour_segments(
        self,
        lines,
        points_2d: np.ndarray,
    ) -> List[np.ndarray]:
        """Extract connected contour segments from VTK lines.

        Args:
            lines: vtkCellArray of lines
            points_2d: Nx2 array of 2D point coordinates

        Returns:
            List of contour arrays, each Mx2
        """
        import vtk

        contours = []
        id_list = vtk.vtkIdList()
        lines.InitTraversal()

        while lines.GetNextCell(id_list):
            n_ids = id_list.GetNumberOfIds()
            if n_ids < 2:
                continue

            segment = []
            for i in range(n_ids):
                pt_id = id_list.GetId(i)
                if pt_id < len(points_2d):
                    segment.append(points_2d[pt_id])

            if len(segment) >= 2:
                contours.append(np.array(segment))

        # Try to join contours that share endpoints
        joined = self._join_contours(contours)

        return joined

    def _join_contours(
        self,
        contours: List[np.ndarray],
        tolerance: float = 1e-3,
    ) -> List[np.ndarray]:
        """Join contour segments that share endpoints.

        Args:
            contours: List of contour arrays
            tolerance: Distance tolerance for joining

        Returns:
            List of joined contours
        """
        if not contours:
            return []

        # Simple greedy joining
        result = []
        remaining = list(contours)

        while remaining:
            current = remaining.pop(0)
            changed = True

            while changed:
                changed = False
                new_remaining = []

                for other in remaining:
                    # Check if endpoints match
                    dist_start_start = np.linalg.norm(current[0] - other[0])
                    dist_start_end = np.linalg.norm(current[0] - other[-1])
                    dist_end_start = np.linalg.norm(current[-1] - other[0])
                    dist_end_end = np.linalg.norm(current[-1] - other[-1])

                    if dist_end_start < tolerance:
                        # Join: current end to other start
                        current = np.vstack([current, other[1:]])
                        changed = True
                    elif dist_end_end < tolerance:
                        # Join: current end to other end (reverse other)
                        current = np.vstack([current, other[-2::-1]])
                        changed = True
                    elif dist_start_start < tolerance:
                        # Join: other end to current start (reverse other)
                        current = np.vstack([other[::-1], current[1:]])
                        changed = True
                    elif dist_start_end < tolerance:
                        # Join: other to current start
                        current = np.vstack([other[:-1], current])
                        changed = True
                    else:
                        new_remaining.append(other)

                remaining = new_remaining

            result.append(current)

        return result

    def _filter_contour_containing_center(
        self,
        contours: List[np.ndarray],
    ) -> List[np.ndarray]:
        """Filter contours to only keep the one containing the plane center (0, 0).

        This is useful when multiple vessels intersect the plane but we only want
        the vessel that the centerline/path point belongs to.

        Args:
            contours: List of contour arrays (Nx2 in physical coordinates)

        Returns:
            List containing only the contour that contains the origin, or empty if none
        """
        from matplotlib.path import Path as MplPath

        for contour in contours:
            if len(contour) < 3:
                continue

            # Check if the contour contains the origin (0, 0) which is the plane center
            # This corresponds to the centerline/path point location
            try:
                path = MplPath(contour)
                if path.contains_point((0.0, 0.0)):
                    return [contour]
            except Exception:
                continue

        # If no contour contains the center, return empty list
        return []

    def _rasterize_contours(self, contours: List[np.ndarray]) -> np.ndarray:
        """Rasterize contours to a binary mask.

        Args:
            contours: List of contour arrays (Nx2 in physical coordinates)
                      where column 0 is u (axis_u direction) and column 1 is v (axis_v direction)

        Returns:
            Binary mask (0/255) as uint8 array
        """
        from PIL import Image, ImageDraw

        # PIL Image: size is (width, height), coordinates are (x, y) = (col, row)
        # We want the output array to match the image sampling:
        #   - array[row, col] where row corresponds to v, col corresponds to u
        #   - u increases left to right (col increases)
        #   - v increases top to bottom (row increases)
        mask = Image.new('L', (self.image_size_px, self.image_size_px), 0)
        draw = ImageDraw.Draw(mask)

        # Convert physical coordinates to pixel coordinates
        half_size = self.image_size_cm / 2
        scale = self.image_size_px / self.image_size_cm

        for contour in contours:
            if len(contour) < 3:
                continue

            # Convert to pixel coordinates
            # Physical coords: u in [-half_size, half_size], v in [-half_size, half_size]
            # Pixel coords: px (x/col) in [0, size_px-1], py (y/row) in [0, size_px-1]
            # u -> px: u = -half_size maps to px = 0, u = +half_size maps to px = size_px-1
            # v -> py: v = -half_size maps to py = 0, v = +half_size maps to py = size_px-1
            pixel_coords = []
            for pt in contour:
                # pt[0] is u coordinate, pt[1] is v coordinate
                px = int((pt[0] + half_size) * scale)
                py = int((pt[1] + half_size) * scale)
                # Clamp to valid range
                px = max(0, min(self.image_size_px - 1, px))
                py = max(0, min(self.image_size_px - 1, py))
                pixel_coords.append((px, py))

            # Close the contour if not already closed
            if np.linalg.norm(contour[0] - contour[-1]) > 1e-6:
                pixel_coords.append(pixel_coords[0])

            # Draw filled polygon
            if len(pixel_coords) >= 3:
                draw.polygon(pixel_coords, fill=255)

        return np.array(mask, dtype=np.uint8)

    def generate_mask(self, plane: ExtractedPlane) -> np.ndarray:
        """Generate a segmentation mask for a plane.

        This is the main entry point for mask generation.

        Args:
            plane: ExtractedPlane object

        Returns:
            Binary mask as uint8 array (0/255)
        """
        return self.slice_plane(plane)

    def generate_masks(self, planes: List[ExtractedPlane]) -> List[np.ndarray]:
        """Generate masks for multiple planes.

        Args:
            planes: List of ExtractedPlane objects

        Returns:
            List of binary masks
        """
        masks = []
        for plane in planes:
            mask = self.generate_mask(plane)
            masks.append(mask)
        return masks
