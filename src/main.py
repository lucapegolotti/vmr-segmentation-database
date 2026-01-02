"""Main orchestration for VMR segmentation database generation."""

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .centerline import CenterlineHandler, PathPoint, VesselPath
from .config import Config
from .contour_slicer import ContourSlicer
from .image_processor import ImageProcessor
from .output_writer import OutputWriter
from .plane_extractor import PlaneExtractor, ExtractedPlane
from .surface_slicer import SurfaceSlicer
from .vmr_handler import VMRHandler, ModelFiles

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
    ]
)
logger = logging.getLogger(__name__)


def _compute_shape_metrics(mask: np.ndarray) -> tuple:
    """Compute shape metrics of a binary mask.

    Args:
        mask: Binary mask (0/255)

    Returns:
        Tuple of (aspect_ratio, convexity, has_straight_edge)
        - aspect_ratio: major_axis / minor_axis (1.0 = circle, higher = elongated)
        - convexity: area / convex_hull_area (1.0 = convex, lower = has indentations)
        - has_straight_edge: True if contour has a long straight segment (outlet clipping)
    """
    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return 1.0, 1.0, False

    # Use the largest contour
    largest_contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest_contour)

    if area == 0:
        return 1.0, 1.0, False

    # Aspect ratio from fitted ellipse
    aspect_ratio = 1.0
    if len(largest_contour) >= 5:
        ellipse = cv2.fitEllipse(largest_contour)
        (center, (width, height), angle) = ellipse
        major = max(width, height)
        minor = min(width, height)
        if minor > 0:
            aspect_ratio = major / minor

    # Convexity: area / convex_hull_area
    hull = cv2.convexHull(largest_contour)
    hull_area = cv2.contourArea(hull)
    convexity = area / hull_area if hull_area > 0 else 1.0

    # Check for straight edges (outlet clipping)
    # Use polygon approximation and check for long straight segments
    perimeter = cv2.arcLength(largest_contour, closed=True)
    # Approximate with low epsilon to keep details
    approx = cv2.approxPolyDP(largest_contour, 0.02 * perimeter, closed=True)

    has_straight_edge = False
    if len(approx) >= 3:
        points = approx.reshape(-1, 2)
        n_points = len(points)

        # Check each edge length relative to perimeter
        # A straight clipped edge will be unusually long compared to curved segments
        for i in range(n_points):
            p1 = points[i]
            p2 = points[(i + 1) % n_points]
            edge_length = np.linalg.norm(p2 - p1)

            # If any single edge is more than 25% of the perimeter, it's likely a straight cut
            if edge_length > 0.25 * perimeter:
                has_straight_edge = True
                break

    return aspect_ratio, convexity, has_straight_edge


def _mask_contains_other_centerlines(
    mask: np.ndarray,
    plane,  # ExtractedPlane
    current_vessel_name: str,
    all_paths: list,  # List[VesselPath]
    image_size_cm: float,
    image_size_px: int,
) -> bool:
    """Check if the mask contains centerline points from other vessels.

    This detects bifurcation regions where multiple vessels intersect the plane.

    Args:
        mask: Binary mask (0/255)
        plane: ExtractedPlane with center and orientation
        current_vessel_name: Name of the current vessel being processed
        all_paths: List of all vessel paths
        image_size_cm: Physical size of the image
        image_size_px: Pixel size of the image

    Returns:
        True if mask contains centerline points from other vessels
    """
    half_size = image_size_cm / 2
    scale = image_size_px / image_size_cm

    for path in all_paths:
        # Skip the current vessel
        if path.name == current_vessel_name:
            continue

        # Check each point in the other vessel's path
        for point in path.points:
            # Project the 3D point onto the plane's 2D coordinate system
            relative = point.position - plane.center

            # Get coordinates in plane's local system
            u = np.dot(relative, plane.axis_u)
            v = np.dot(relative, plane.axis_v)

            # Check if within the plane's extent
            if abs(u) > half_size or abs(v) > half_size:
                continue

            # Check distance from plane (along tangent/normal direction)
            dist_from_plane = abs(np.dot(relative, plane.tangent))
            if dist_from_plane > 0.1:  # Only consider points very close to the plane (0.1 cm = 1mm)
                continue

            # Convert to pixel coordinates
            px = int((u + half_size) * scale)
            py = int((v + half_size) * scale)

            # Clamp to valid range
            px = max(0, min(image_size_px - 1, px))
            py = max(0, min(image_size_px - 1, py))

            # Check if this point is inside the mask
            if mask[py, px] > 127:
                return True

    return False


def process_model_with_contours(
    files: ModelFiles,
    config: Config,
    image_processor: ImageProcessor,
    plane_extractor: PlaneExtractor,
    contour_slicer: ContourSlicer,
    output_writer: OutputWriter,
) -> dict:
    """Process a model using contour files for mask generation.

    When using contours, each contour defines both the plane location
    and the mask. We extract image planes at each contour's position.

    Args:
        files: ModelFiles object with paths
        config: Configuration
        image_processor: ImageProcessor instance
        plane_extractor: PlaneExtractor instance
        contour_slicer: ContourSlicer instance
        output_writer: OutputWriter instance

    Returns:
        Dictionary with processing statistics
    """
    stats = {
        "model_name": files.model_name,
        "vessels_processed": 0,
        "images_generated": 0,
        "skipped_slices": 0,
        "modality": files.modality,
    }

    logger.info(f"Processing model (contour mode): {files.model_name}")

    # Check for segmentation files
    if not files.segmentation_files:
        logger.warning(f"No segmentation files found for {files.model_name}")
        return stats

    # Load image volume
    logger.info(f"Loading image: {files.image_path}")
    volume = image_processor.load_vti(files.image_path, files.modality)
    stats["modality"] = volume.modality

    # Load all contour files
    logger.info(f"Loading {len(files.segmentation_files)} contour files...")
    contour_groups = contour_slicer.load_all_contours(files.segmentation_files)

    if not contour_groups:
        logger.warning(f"No valid contours found for {files.model_name}")
        return stats

    # Process each contour group (vessel)
    for vessel_name, contour_group in contour_groups.items():
        logger.info(f"Processing vessel: {vessel_name} ({len(contour_group)} contours)")

        # Start collecting vessel data
        output_writer.start_vessel(files.model_name, vessel_name, volume.modality)

        # Process each contour
        for idx, contour in enumerate(contour_group.contours):
            # Get plane axes from the contour
            axis_u, axis_v = contour_slicer.get_plane_axes(contour)

            # Apply rotation angles
            for angle in config.rotation_angles:
                # Rotate axes if needed
                rotated_u, rotated_v = axis_u, axis_v
                if abs(angle) > 1e-6:
                    rotated_u, rotated_v = plane_extractor._rotate_axes(
                        axis_u, axis_v, contour.tangent, angle
                    )

                # Sample the image plane at contour location
                plane_data = image_processor.sample_plane(
                    volume=volume,
                    center=contour.center,
                    axis_u=rotated_u,
                    axis_v=rotated_v,
                    size_cm=config.image_size_cm,
                    size_px=config.image_size_px,
                )

                if plane_data is None:
                    if config.skip_boundary_slices:
                        logger.debug(
                            f"Skipping contour {idx} at angle {angle}° "
                            f"(outside volume bounds)"
                        )
                        stats["skipped_slices"] += 1
                        continue

                # Generate mask from contour
                # Note: mask is generated at base orientation, need to rotate if angle != 0
                if abs(angle) < 1e-6:
                    mask = contour_slicer.generate_mask_from_contour(contour)
                else:
                    # For rotated planes, we need to rotate the mask
                    base_mask = contour_slicer.generate_mask_from_contour(contour)
                    # Rotate the mask image
                    center = (config.image_size_px // 2, config.image_size_px // 2)
                    rot_matrix = cv2.getRotationMatrix2D(center, -angle, 1.0)
                    mask = cv2.warpAffine(
                        base_mask, rot_matrix,
                        (config.image_size_px, config.image_size_px),
                        flags=cv2.INTER_NEAREST,
                    )

                # Check mask fill ratio
                fill_ratio = mask.sum() / (mask.size * 255)
                if fill_ratio < config.min_mask_fill_ratio:
                    logger.debug(
                        f"Skipping contour {idx} (fill ratio {fill_ratio:.4f} < {config.min_mask_fill_ratio})"
                    )
                    stats["skipped_slices"] += 1
                    continue

                # Check shape metrics
                aspect_ratio, convexity, has_straight_edge = _compute_shape_metrics(mask)
                if aspect_ratio > config.max_aspect_ratio:
                    logger.debug(
                        f"Skipping contour {idx} (aspect ratio {aspect_ratio:.2f} > {config.max_aspect_ratio})"
                    )
                    stats["skipped_slices"] += 1
                    continue
                if convexity < config.min_convexity:
                    logger.debug(
                        f"Skipping contour {idx} (convexity {convexity:.2f} < {config.min_convexity})"
                    )
                    stats["skipped_slices"] += 1
                    continue

                # Create ExtractedPlane object for output
                plane = ExtractedPlane(
                    image=plane_data,
                    center=contour.center.copy(),
                    tangent=contour.tangent.copy(),
                    axis_u=rotated_u,
                    axis_v=rotated_v,
                    rotation_angle=angle,
                    path_index=idx,
                    vessel_name=vessel_name,
                )

                # Add plane to vessel data
                output_writer.add_plane(
                    plane=plane,
                    mask=mask,
                    model_name=files.model_name,
                )

                stats["images_generated"] += 1

        # Finish vessel and write NumPy files
        output_writer.finish_vessel(files.model_name, vessel_name)
        stats["vessels_processed"] += 1

    # Write model summary
    output_writer.write_model_summary(files.model_name, stats)

    logger.info(
        f"Completed {files.model_name}: "
        f"{stats['images_generated']} images from {stats['vessels_processed']} vessels"
    )

    return stats


def process_model(
    files: ModelFiles,
    config: Config,
    image_processor: ImageProcessor,
    centerline_handler: CenterlineHandler,
    plane_extractor: PlaneExtractor,
    surface_slicer: SurfaceSlicer,
    output_writer: OutputWriter,
) -> dict:
    """Process a single model and generate outputs.

    Args:
        files: ModelFiles object with paths
        config: Configuration
        image_processor: ImageProcessor instance
        centerline_handler: CenterlineHandler instance
        plane_extractor: PlaneExtractor instance
        surface_slicer: SurfaceSlicer instance
        output_writer: OutputWriter instance

    Returns:
        Dictionary with processing statistics
    """
    stats = {
        "model_name": files.model_name,
        "vessels_processed": 0,
        "images_generated": 0,
        "skipped_slices": 0,
        "modality": files.modality,
    }

    logger.info(f"Processing model: {files.model_name}")

    # Load image volume
    logger.info(f"Loading image: {files.image_path}")
    volume = image_processor.load_vti(files.image_path, files.modality)
    stats["modality"] = volume.modality

    # Load surface for mask generation
    logger.info(f"Loading surface: {files.surface_path}")
    if not surface_slicer.load_surface(files.surface_path):
        logger.error(f"Failed to load surface for {files.model_name}")
        return stats

    # Load paths/centerlines
    logger.info("Loading vessel paths...")
    paths = centerline_handler.load_all_paths(
        path_files=files.path_files,
        centerlines_path=files.centerlines_path,
    )

    if not paths:
        logger.warning(f"No paths found for {files.model_name}")
        return stats

    stats["vessels_processed"] = len(paths)

    # Process each vessel path
    for path in paths:
        logger.info(f"Processing vessel: {path.name} ({len(path)} points)")

        # Start collecting vessel data
        output_writer.start_vessel(files.model_name, path.name, volume.modality)

        # Extract planes
        planes = plane_extractor.extract_planes_from_path(
            volume=volume,
            path=path,
            sampling_distance=config.sampling_distance,
        )

        # Generate masks and write outputs
        for plane in planes:
            mask = surface_slicer.generate_mask(plane)

            # Check mask fill ratio - skip slices with insufficient mask coverage
            fill_ratio = mask.sum() / (mask.size * 255)  # mask is 0/255
            if fill_ratio < config.min_mask_fill_ratio:
                logger.debug(
                    f"Skipping slice {plane.path_index} (fill ratio {fill_ratio:.4f} < {config.min_mask_fill_ratio})"
                )
                stats["skipped_slices"] += 1
                continue

            # Check if mask contains centerline points from other vessels (bifurcation)
            if _mask_contains_other_centerlines(
                mask=mask,
                plane=plane,
                current_vessel_name=path.name,
                all_paths=paths,
                image_size_cm=config.image_size_cm,
                image_size_px=config.image_size_px,
            ):
                logger.debug(
                    f"Skipping slice {plane.path_index} (mask contains other vessel centerlines)"
                )
                stats["skipped_slices"] += 1
                continue

            # Check shape metrics - skip elongated, irregular, or clipped shapes
            aspect_ratio, convexity, has_straight_edge = _compute_shape_metrics(mask)
            if aspect_ratio > config.max_aspect_ratio:
                logger.debug(
                    f"Skipping slice {plane.path_index} (aspect ratio {aspect_ratio:.2f} > {config.max_aspect_ratio})"
                )
                stats["skipped_slices"] += 1
                continue
            if convexity < config.min_convexity:
                logger.debug(
                    f"Skipping slice {plane.path_index} (convexity {convexity:.2f} < {config.min_convexity})"
                )
                stats["skipped_slices"] += 1
                continue
            if has_straight_edge:
                logger.debug(
                    f"Skipping slice {plane.path_index} (has straight edge, likely outlet clipping)"
                )
                stats["skipped_slices"] += 1
                continue

            # Add plane to vessel data (overlay is written immediately if enabled)
            output_writer.add_plane(
                plane=plane,
                mask=mask,
                model_name=files.model_name,
            )

            stats["images_generated"] += 1

        # Finish vessel and write NumPy files
        output_writer.finish_vessel(files.model_name, path.name)

    # Write model summary
    output_writer.write_model_summary(files.model_name, stats)

    logger.info(
        f"Completed {files.model_name}: "
        f"{stats['images_generated']} images from {stats['vessels_processed']} vessels"
    )

    return stats


def _format_duration(seconds: float) -> str:
    """Format seconds into human-readable duration."""
    if seconds < 60:
        return f"{seconds:.0f}s"
    elif seconds < 3600:
        minutes = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{minutes}m {secs}s"
    else:
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        return f"{hours}h {minutes}m"


def _get_processed_models(output_dir: Path) -> set:
    """Get set of model names that have already been processed.

    A model is considered processed if it has a summary.json file in its output directory.

    Args:
        output_dir: Base output directory

    Returns:
        Set of model names that have been processed
    """
    processed = set()
    if not output_dir.exists():
        return processed

    for model_dir in output_dir.iterdir():
        if model_dir.is_dir():
            summary_file = model_dir / "summary.json"
            if summary_file.exists():
                processed.add(model_dir.name)

    return processed


def main(config_path: Optional[str] = None, **overrides):
    """Main entry point for database generation.

    Args:
        config_path: Optional path to config YAML file
        **overrides: Configuration overrides
    """
    # Load or create configuration
    if config_path and Path(config_path).exists():
        config = Config.from_yaml(config_path)
        logger.info(f"Loaded config from {config_path}")
    else:
        config = Config()
        logger.info("Using default configuration")

    # Apply overrides
    for key, value in overrides.items():
        if hasattr(config, key) and value is not None:
            setattr(config, key, value)

    # Log configuration
    logger.info(f"Output directory: {config.output_dir}")
    logger.info(f"Mask source: {config.mask_source}")
    logger.info(f"Image size: {config.image_size_px}px ({config.image_size_cm}cm = {config.image_size_cm * 10}mm)")
    logger.info(f"Sampling distance: {config.sampling_distance}cm = {config.sampling_distance * 10}mm")
    logger.info(f"Rotation angles: {config.rotation_angles}")

    # Check for already processed models
    output_path = Path(config.output_dir)
    already_processed = _get_processed_models(output_path)
    if already_processed:
        logger.info(f"Found {len(already_processed)} already processed models in output directory")

    # Initialize components
    vmr_handler = VMRHandler(config)

    image_processor = ImageProcessor(
        ct_window_center=config.ct_window_center,
        ct_window_width=config.ct_window_width,
        mri_percentile_low=config.mri_percentile_low,
        mri_percentile_high=config.mri_percentile_high,
    )

    centerline_handler = CenterlineHandler()

    plane_extractor = PlaneExtractor(
        image_processor=image_processor,
        image_size_cm=config.image_size_cm,
        image_size_px=config.image_size_px,
        rotation_angles=config.rotation_angles,
        skip_boundary_slices=config.skip_boundary_slices,
    )

    surface_slicer = SurfaceSlicer(
        image_size_cm=config.image_size_cm,
        image_size_px=config.image_size_px,
    )

    contour_slicer = ContourSlicer(
        image_size_cm=config.image_size_cm,
        image_size_px=config.image_size_px,
    )

    output_writer = OutputWriter(
        output_dir=Path(config.output_dir),
        generate_overlay=config.generate_overlay,
        overlay_color=config.overlay_color,
        overlay_opacity=config.overlay_opacity,
        image_size_px=config.image_size_px,
        image_size_cm=config.image_size_cm,
    )

    # Process models
    models_processed = []
    total_images = 0
    start_time = time.time()
    model_times = []

    # Get eligible models and filter out already processed ones
    eligible_models = vmr_handler.get_eligible_models()
    models_to_process = [m for m in eligible_models if m.name not in already_processed]
    total_to_process = len(models_to_process)
    skipped_count = len(eligible_models) - total_to_process

    if skipped_count > 0:
        logger.info(f"Skipping {skipped_count} already processed models")
    logger.info(f"Will attempt to process {total_to_process} models (some may be skipped if files are missing)")

    models_attempted = 0
    for files in vmr_handler.iter_models(models=models_to_process):
        models_attempted += 1
        model_start = time.time()
        try:
            # Dispatch to appropriate processing function based on mask_source
            if config.mask_source == "contour":
                stats = process_model_with_contours(
                    files=files,
                    config=config,
                    image_processor=image_processor,
                    plane_extractor=plane_extractor,
                    contour_slicer=contour_slicer,
                    output_writer=output_writer,
                )
            else:
                stats = process_model(
                    files=files,
                    config=config,
                    image_processor=image_processor,
                    centerline_handler=centerline_handler,
                    plane_extractor=plane_extractor,
                    surface_slicer=surface_slicer,
                    output_writer=output_writer,
                )

            models_processed.append(files.model_name)
            total_images += stats["images_generated"]

        except Exception as e:
            logger.error(f"Error processing {files.model_name}: {e}")
            continue

        # Calculate timing
        model_time = time.time() - model_start
        model_times.append(model_time)
        elapsed = time.time() - start_time

        # Calculate ETA based on average time per model
        # Note: ETA is approximate since we don't know how many models will be skipped
        avg_time = sum(model_times) / len(model_times)
        remaining_estimate = total_to_process - models_attempted
        eta = avg_time * remaining_estimate

        logger.info(
            f"Progress: {models_attempted}/{total_to_process} models | "
            f"Elapsed: {_format_duration(elapsed)} | "
            f"ETA: ~{_format_duration(eta)}"
        )

    # Write database manifest
    config_summary = {
        "image_size_cm": config.image_size_cm,
        "image_size_px": config.image_size_px,
        "sampling_distance": config.sampling_distance,
        "rotation_angles": config.rotation_angles,
        "ct_window_center": config.ct_window_center,
        "ct_window_width": config.ct_window_width,
        "modalities": config.modalities,
        "anatomy": config.anatomy,
        "species": config.species,
        "mask_source": config.mask_source,
    }

    output_writer.write_database_manifest(
        models_processed=models_processed,
        total_images=total_images,
        config_summary=config_summary,
    )

    total_time = time.time() - start_time
    skipped_missing_files = total_to_process - models_attempted
    skip_parts = []
    if skipped_count > 0:
        skip_parts.append(f"{skipped_count} already processed")
    if skipped_missing_files > 0:
        skip_parts.append(f"{skipped_missing_files} missing files")
    skip_msg = f" ({', '.join(skip_parts)})" if skip_parts else ""

    logger.info(
        f"Database generation complete: "
        f"{len(models_processed)} models processed{skip_msg}, {total_images} images | "
        f"Total time: {_format_duration(total_time)}"
    )


def cli():
    """Command-line interface."""
    parser = argparse.ArgumentParser(
        description="Generate VMR segmentation database"
    )

    parser.add_argument(
        "--config", "-c",
        type=str,
        help="Path to configuration YAML file",
    )

    parser.add_argument(
        "--output", "-o",
        type=str,
        help="Output directory",
    )

    parser.add_argument(
        "--max-models", "-m",
        type=int,
        help="Maximum number of models to process",
    )

    parser.add_argument(
        "--anatomy", "-a",
        type=str,
        help="Filter by anatomy (e.g., Aorta, Coronary)",
    )

    parser.add_argument(
        "--species", "-s",
        type=str,
        help="Filter by species (Human, Animal)",
    )

    parser.add_argument(
        "--image-size-px",
        type=int,
        help="Output image size in pixels",
    )

    parser.add_argument(
        "--image-size-cm",
        type=float,
        help="Physical size of extracted planes in cm (VMR uses cm! Use 2.0 for 20mm)",
    )

    parser.add_argument(
        "--sampling-distance",
        type=float,
        help="Distance between slices in cm (e.g., 0.1 = 1mm)",
    )

    parser.add_argument(
        "--rotation-angles",
        type=str,
        help="Rotation angles (comma-separated, e.g., '0,45,90,135')",
    )

    parser.add_argument(
        "--mask-source",
        type=str,
        choices=["surface", "contour"],
        help="Source for mask generation: 'surface' (VTP mesh) or 'contour' (.ctgr files)",
    )

    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging",
    )

    args = parser.parse_args()

    # Set log level
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Parse rotation angles
    rotation_angles = None
    if args.rotation_angles:
        rotation_angles = [float(x.strip()) for x in args.rotation_angles.split(",")]

    # Build overrides
    overrides = {}
    if args.output:
        overrides["output_dir"] = args.output
    if args.max_models:
        overrides["max_models"] = args.max_models
    if args.anatomy:
        overrides["anatomy"] = args.anatomy
    if args.species:
        overrides["species"] = args.species
    if args.image_size_px:
        overrides["image_size_px"] = args.image_size_px
    if args.image_size_cm:
        overrides["image_size_cm"] = args.image_size_cm
    if args.sampling_distance:
        overrides["sampling_distance"] = args.sampling_distance
    if rotation_angles:
        overrides["rotation_angles"] = rotation_angles
    if args.mask_source:
        overrides["mask_source"] = args.mask_source

    # Run
    main(config_path=args.config, **overrides)


if __name__ == "__main__":
    cli()
