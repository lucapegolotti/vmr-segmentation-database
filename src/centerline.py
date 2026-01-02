"""Path and centerline handling for vessel data."""

import logging
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class PathPoint:
    """A single point along a vessel path."""
    position: np.ndarray  # (3,) xyz coordinates
    tangent: np.ndarray  # (3,) normalized tangent vector
    normal: np.ndarray  # (3,) normal vector (perpendicular to tangent)
    binormal: np.ndarray  # (3,) binormal vector (tangent x normal)

    def get_rotation_matrix(self) -> np.ndarray:
        """Get rotation matrix from local to world coordinates.

        Returns:
            3x3 rotation matrix where columns are [normal, binormal, tangent]
        """
        return np.column_stack([self.normal, self.binormal, self.tangent])


@dataclass
class VesselPath:
    """A complete path along a vessel."""
    name: str
    points: List[PathPoint]

    def __len__(self) -> int:
        return len(self.points)

    def get_total_length(self) -> float:
        """Calculate total arc length of the path.

        Returns:
            Total length in the same units as point coordinates
        """
        total = 0.0
        for i in range(1, len(self.points)):
            total += np.linalg.norm(
                self.points[i].position - self.points[i-1].position
            )
        return total

    def get_points_by_distance(self, sampling_distance: float) -> List[PathPoint]:
        """Get points sampled at a fixed distance interval along the path.

        Args:
            sampling_distance: Distance between samples (same units as coordinates)

        Returns:
            List of PathPoint objects
        """
        if sampling_distance <= 0:
            return []

        total_length = self.get_total_length()
        if total_length == 0:
            return [self.points[0]] if self.points else []

        # Calculate number of points based on path length
        num_points = max(1, int(total_length / sampling_distance) + 1)

        return self.get_evenly_spaced_points(num_points)

    def get_evenly_spaced_points(self, num_points: int) -> List[PathPoint]:
        """Get evenly spaced points along the path.

        Args:
            num_points: Number of points to return

        Returns:
            List of PathPoint objects
        """
        if num_points <= 0:
            return []
        if num_points == 1:
            return [self.points[len(self.points) // 2]]
        if num_points >= len(self.points):
            return self.points.copy()

        # Calculate cumulative arc length
        arc_lengths = [0.0]
        for i in range(1, len(self.points)):
            dist = np.linalg.norm(
                self.points[i].position - self.points[i-1].position
            )
            arc_lengths.append(arc_lengths[-1] + dist)

        total_length = arc_lengths[-1]
        if total_length == 0:
            return [self.points[0]] * num_points

        # Select evenly spaced points by arc length
        target_distances = np.linspace(0, total_length, num_points)
        selected_points = []

        arc_idx = 0
        for target in target_distances:
            # Find the segment containing this distance
            while arc_idx < len(arc_lengths) - 1 and arc_lengths[arc_idx + 1] < target:
                arc_idx += 1

            # Use the closest point (could interpolate for smoother results)
            if arc_idx >= len(self.points):
                arc_idx = len(self.points) - 1
            selected_points.append(self.points[arc_idx])

        return selected_points


class CenterlineHandler:
    """Handles loading and processing of vessel centerlines/paths."""

    def load_path_file(self, path: Path) -> Optional[VesselPath]:
        """Load a .pth path file.

        Args:
            path: Path to .pth file

        Returns:
            VesselPath object or None if loading fails
        """
        try:
            # Read file content
            with open(path, 'r') as f:
                content = f.read()

            # VMR .pth files have multiple root elements which isn't valid XML
            # Remove XML declaration and wrap in a root element
            # Remove XML declaration if present
            if content.startswith('<?xml'):
                # Find end of XML declaration
                end_decl = content.find('?>')
                if end_decl != -1:
                    content = content[end_decl + 2:].strip()

            # Wrap in a root element to make valid XML
            wrapped = f"<root>{content}</root>"
            root = ET.fromstring(wrapped)

            # Find path_points element
            path_points_elem = root.find(".//path_points")
            if path_points_elem is None:
                logger.warning(f"No path_points found in {path}")
                return None

            points = []
            for pp in path_points_elem.findall("path_point"):
                pos_elem = pp.find("pos")
                tangent_elem = pp.find("tangent")
                rotation_elem = pp.find("rotation")

                if pos_elem is None or tangent_elem is None:
                    continue

                position = np.array([
                    float(pos_elem.get("x")),
                    float(pos_elem.get("y")),
                    float(pos_elem.get("z")),
                ])

                tangent = np.array([
                    float(tangent_elem.get("x")),
                    float(tangent_elem.get("y")),
                    float(tangent_elem.get("z")),
                ])
                tangent = tangent / (np.linalg.norm(tangent) + 1e-10)

                # Get rotation vector if available, otherwise compute from tangent
                if rotation_elem is not None:
                    rotation = np.array([
                        float(rotation_elem.get("x")),
                        float(rotation_elem.get("y")),
                        float(rotation_elem.get("z")),
                    ])
                    # The rotation vector in .pth files is typically the normal
                    normal = rotation / (np.linalg.norm(rotation) + 1e-10)
                else:
                    # Compute normal from tangent using a reference vector
                    normal = self._compute_normal(tangent)

                # Ensure normal is perpendicular to tangent
                normal = normal - np.dot(normal, tangent) * tangent
                normal = normal / (np.linalg.norm(normal) + 1e-10)

                # Compute binormal
                binormal = np.cross(tangent, normal)
                binormal = binormal / (np.linalg.norm(binormal) + 1e-10)

                points.append(PathPoint(
                    position=position,
                    tangent=tangent,
                    normal=normal,
                    binormal=binormal,
                ))

            if not points:
                logger.warning(f"No valid points in {path}")
                return None

            vessel_name = path.stem
            logger.debug(f"Loaded path '{vessel_name}' with {len(points)} points")

            return VesselPath(name=vessel_name, points=points)

        except Exception as e:
            logger.error(f"Error loading path file {path}: {e}")
            return None

    def load_centerlines_vtp(self, path: Path) -> List[VesselPath]:
        """Load centerlines from a VTP file.

        Args:
            path: Path to centerlines.vtp file

        Returns:
            List of VesselPath objects (one per branch)
        """
        import vtk
        from vtk.util.numpy_support import vtk_to_numpy

        try:
            reader = vtk.vtkXMLPolyDataReader()
            reader.SetFileName(str(path))
            reader.Update()

            polydata = reader.GetOutput()

            # Get point coordinates
            points = vtk_to_numpy(polydata.GetPoints().GetData())

            # Try to get normal vectors
            normals = None
            normal_array = polydata.GetPointData().GetArray("CenterlineSectionNormal")
            if normal_array is not None:
                normals = vtk_to_numpy(normal_array)

            # Try to get branch IDs
            branch_ids = None
            branch_array = polydata.GetPointData().GetArray("BranchId")
            if branch_array is not None:
                branch_ids = vtk_to_numpy(branch_array)

            # Extract lines (connectivity)
            lines = polydata.GetLines()
            lines.InitTraversal()

            # Group points by branch
            branches = {}
            id_list = vtk.vtkIdList()

            while lines.GetNextCell(id_list):
                for i in range(id_list.GetNumberOfIds() - 1):
                    pt_id = id_list.GetId(i)
                    next_pt_id = id_list.GetId(i + 1)

                    # Determine branch ID
                    if branch_ids is not None and pt_id < len(branch_ids):
                        bid = int(branch_ids[pt_id])
                    else:
                        bid = 0

                    if bid not in branches:
                        branches[bid] = []

                    branches[bid].append(pt_id)

                # Add last point
                if id_list.GetNumberOfIds() > 0:
                    last_id = id_list.GetId(id_list.GetNumberOfIds() - 1)
                    if branch_ids is not None and last_id < len(branch_ids):
                        bid = int(branch_ids[last_id])
                    else:
                        bid = 0
                    if bid in branches:
                        branches[bid].append(last_id)

            # Convert to VesselPath objects
            vessel_paths = []
            for bid, point_ids in branches.items():
                if bid < 0:  # Skip invalid branch IDs
                    continue

                # Remove duplicates while preserving order
                seen = set()
                unique_ids = []
                for pid in point_ids:
                    if pid not in seen:
                        seen.add(pid)
                        unique_ids.append(pid)

                if len(unique_ids) < 2:
                    continue

                path_points = []
                for i, pid in enumerate(unique_ids):
                    position = points[pid]

                    # Compute tangent from neighboring points
                    if i == 0:
                        tangent = points[unique_ids[1]] - position
                    elif i == len(unique_ids) - 1:
                        tangent = position - points[unique_ids[-2]]
                    else:
                        tangent = points[unique_ids[i+1]] - points[unique_ids[i-1]]

                    tangent = tangent / (np.linalg.norm(tangent) + 1e-10)

                    # Get normal
                    if normals is not None and pid < len(normals):
                        normal = normals[pid]
                        normal = normal / (np.linalg.norm(normal) + 1e-10)
                    else:
                        normal = self._compute_normal(tangent)

                    # Ensure orthogonality
                    normal = normal - np.dot(normal, tangent) * tangent
                    norm_mag = np.linalg.norm(normal)
                    if norm_mag < 1e-10:
                        normal = self._compute_normal(tangent)
                    else:
                        normal = normal / norm_mag

                    binormal = np.cross(tangent, normal)
                    binormal = binormal / (np.linalg.norm(binormal) + 1e-10)

                    path_points.append(PathPoint(
                        position=position,
                        tangent=tangent,
                        normal=normal,
                        binormal=binormal,
                    ))

                vessel_paths.append(VesselPath(
                    name=f"branch_{bid}",
                    points=path_points,
                ))

            logger.info(f"Loaded {len(vessel_paths)} branches from centerlines VTP")
            return vessel_paths

        except Exception as e:
            logger.error(f"Error loading centerlines VTP {path}: {e}")
            return []

    def _compute_normal(self, tangent: np.ndarray) -> np.ndarray:
        """Compute a normal vector perpendicular to the tangent.

        Uses a reference vector approach to ensure consistent orientation.

        Args:
            tangent: Normalized tangent vector

        Returns:
            Normalized normal vector
        """
        # Use reference vectors to compute normal
        ref_vectors = [
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
            np.array([0.0, 0.0, 1.0]),
        ]

        # Find reference vector least parallel to tangent
        best_ref = ref_vectors[0]
        min_dot = abs(np.dot(tangent, ref_vectors[0]))

        for ref in ref_vectors[1:]:
            dot = abs(np.dot(tangent, ref))
            if dot < min_dot:
                min_dot = dot
                best_ref = ref

        # Compute normal via cross product
        normal = np.cross(tangent, best_ref)
        normal = normal / (np.linalg.norm(normal) + 1e-10)

        return normal

    def load_all_paths(
        self,
        path_files: List[Path],
        centerlines_path: Optional[Path] = None,
    ) -> List[VesselPath]:
        """Load all available paths for a model.

        Args:
            path_files: List of .pth files
            centerlines_path: Optional path to centerlines.vtp

        Returns:
            List of VesselPath objects
        """
        all_paths = []

        # Load .pth files first
        for pth_file in path_files:
            path = self.load_path_file(pth_file)
            if path is not None:
                all_paths.append(path)

        # If no paths loaded, try centerlines.vtp
        if not all_paths and centerlines_path is not None:
            all_paths = self.load_centerlines_vtp(centerlines_path)

        logger.info(f"Loaded {len(all_paths)} vessel paths total")
        return all_paths
