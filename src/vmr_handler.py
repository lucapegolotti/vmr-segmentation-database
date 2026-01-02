"""Handler for VMR API interactions and file management."""

import logging
import shutil
import subprocess
import sys
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Optional

from .config import Config

logger = logging.getLogger(__name__)


@dataclass
class ModelFiles:
    """Container for paths to model files."""
    model_name: str
    base_dir: Path
    image_path: Optional[Path] = None
    surface_path: Optional[Path] = None
    path_files: List[Path] = None
    centerlines_path: Optional[Path] = None
    segmentation_files: List[Path] = None  # .ctgr contour files
    modality: str = ""

    def __post_init__(self):
        if self.path_files is None:
            self.path_files = []
        if self.segmentation_files is None:
            self.segmentation_files = []


class VMRHandler:
    """Handles VMR API interactions and model file management."""

    def __init__(self, config: Config):
        """Initialize VMR handler.

        Args:
            config: Configuration object
        """
        self.config = config
        self._client = None
        self._setup_pyvmr()

    def _setup_pyvmr(self):
        """Set up pyvmr in the Python path."""
        pyvmr_src = Path(self.config.pyvmr_path) / "src"
        if str(pyvmr_src) not in sys.path:
            sys.path.insert(0, str(pyvmr_src))

    @property
    def client(self):
        """Lazy-load VMR client."""
        if self._client is None:
            from pyvmr import VMRClient
            self._client = VMRClient(show_progress=True)
        return self._client

    def get_eligible_models(self) -> List:
        """Get list of models that meet our requirements.

        Filters models based on mask_source mode:
        - surface mode: requires VTP surface AND paths
        - contour mode: requires segmentations AND paths

        Returns:
            List of Model objects from pyvmr
        """
        # Build custom filter based on mask_source mode
        def model_filter(m) -> bool:
            # Must have paths (either .pth files or centerlines)
            if not m.has_paths:
                return False

            # Mode-specific requirements
            if self.config.mask_source == "surface":
                # Surface mode: must have VTP surface model
                if not m.has_models:
                    return False
            else:  # contour mode
                # Contour mode: must have segmentation files (.ctgr)
                if not m.has_segmentations:
                    return False

            # Check modality filter
            if self.config.modalities:
                modality_match = any(
                    mod.upper() in (m.image_modality or "").upper()
                    for mod in self.config.modalities
                )
                if not modality_match and m.image_modality:
                    return False
            return True

        models = self.client.search(
            has_images=True,
            species=self.config.species,
            anatomy=self.config.anatomy,
            custom_filter=model_filter,
        )

        # Apply max_models limit
        if self.config.max_models is not None:
            models = models[:self.config.max_models]

        logger.info(f"Found {len(models)} eligible models")
        return models

    def download_model(self, model_name: str, output_dir: Path) -> Path:
        """Download and extract a model.

        Args:
            model_name: Name of the model to download
            output_dir: Directory to extract to

        Returns:
            Path to extracted model directory
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        zip_path = output_dir / f"{model_name}.zip"

        # Download using curl (more reliable than Python requests in some environments)
        url = f"https://www.vascularmodel.com/svprojects/{model_name}.zip"
        logger.info(f"Downloading {model_name}...")

        result = subprocess.run(
            ["curl", "-L", "--max-time", "300", "-o", str(zip_path), url],
            capture_output=True,
            text=True,
        )

        if result.returncode != 0:
            raise RuntimeError(f"Failed to download {model_name}: {result.stderr}")

        # Extract
        logger.info(f"Extracting {model_name}...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(output_dir)

        # Remove zip file
        zip_path.unlink()

        return output_dir / model_name

    def locate_model_files(self, model_dir: Path, model_name: str, modality: str = "") -> ModelFiles:
        """Locate all relevant files within an extracted model.

        Args:
            model_dir: Path to extracted model directory
            model_name: Name of the model
            modality: Image modality (CT, MR, etc.)

        Returns:
            ModelFiles object with paths to all files
        """
        files = ModelFiles(
            model_name=model_name,
            base_dir=model_dir,
            modality=modality,
        )

        # Find image file (VTI)
        images_dir = model_dir / "Images"
        if images_dir.exists():
            vti_files = list(images_dir.glob("*.vti"))
            if vti_files:
                files.image_path = vti_files[0]
                logger.debug(f"Found image: {files.image_path}")

        # Find surface model (VTP in Models directory)
        models_dir = model_dir / "Models"
        if models_dir.exists():
            vtp_files = list(models_dir.glob("*.vtp"))
            if vtp_files:
                files.surface_path = vtp_files[0]
                logger.debug(f"Found surface: {files.surface_path}")

        # Find path files
        paths_dir = model_dir / "Paths"
        if paths_dir.exists():
            files.path_files = list(paths_dir.glob("*.pth"))
            logger.debug(f"Found {len(files.path_files)} path files")

        # Find segmentation/contour files (.ctgr)
        segmentations_dir = model_dir / "Segmentations"
        if segmentations_dir.exists():
            files.segmentation_files = list(segmentations_dir.glob("*.ctgr"))
            logger.debug(f"Found {len(files.segmentation_files)} segmentation files")

        # Find pre-computed centerlines (in ROMSimulations)
        rom_dir = model_dir / "ROMSimulations"
        if rom_dir.exists():
            centerline_files = list(rom_dir.glob("*/centerlines.vtp"))
            if centerline_files:
                files.centerlines_path = centerline_files[0]
                logger.debug(f"Found centerlines: {files.centerlines_path}")

        return files

    def cleanup_model(self, model_dir: Path) -> None:
        """Remove downloaded model files.

        Args:
            model_dir: Path to model directory to remove
        """
        if model_dir.exists():
            shutil.rmtree(model_dir)
            logger.debug(f"Cleaned up {model_dir}")

    def iter_models(self, models: Optional[List] = None) -> Iterator[ModelFiles]:
        """Iterate over models, downloading one at a time.

        Models are pre-filtered by get_eligible_models() to only include those
        with the required files (paths, surface/segmentations based on mode).

        Args:
            models: Optional list of Model objects to process. If None, calls get_eligible_models().

        Yields:
            ModelFiles for each eligible model
        """
        temp_dir = self.config.get_temp_path()
        temp_dir.mkdir(parents=True, exist_ok=True)

        if models is None:
            models = self.get_eligible_models()

        for model in models:
            model_dir = None
            try:
                # Download and extract
                model_dir = self.download_model(model.name, temp_dir)

                # Locate files
                files = self.locate_model_files(
                    model_dir,
                    model.name,
                    modality=model.image_modality or "",
                )

                # Validate required files exist (API metadata may not match actual archive contents)
                if files.image_path is None:
                    logger.warning(f"Skipping {model.name}: no image file found")
                    continue

                if self.config.mask_source == "surface" and files.surface_path is None:
                    logger.warning(f"Skipping {model.name}: no surface model found")
                    continue

                if not files.path_files and files.centerlines_path is None:
                    logger.warning(f"Skipping {model.name}: no path files found")
                    continue

                yield files

            except Exception as e:
                logger.error(f"Error processing {model.name}: {e}")
                continue

            finally:
                # Cleanup
                if model_dir is not None:
                    self.cleanup_model(model_dir)
