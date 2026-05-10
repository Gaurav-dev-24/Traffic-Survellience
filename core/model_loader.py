"""YOLO model loading, validation, and device placement.

The ``ModelLoader`` class is the single responsible unit for acquiring
and validating the YOLO model weights.  It selects the inference device
automatically (CUDA GPU if available, else CPU) unless overridden via
``GlobalConfig.DEVICE``.
"""

from __future__ import annotations

from pathlib import Path

import torch
from ultralytics import YOLO

from config.global_config import CONFIG
from utils.logger import get_logger

logger = get_logger(__name__)


class ModelLoader:
    """Static factory for loading and validating YOLO models.

    All methods are class-level so the loader itself never needs
    to be instantiated.
    """

    @classmethod
    def load(cls) -> YOLO:
        """Load the YOLO model and move it to the resolved device.

        If ``MODEL_PATH`` is not a local file, Ultralytics will
        automatically download the weights from its hub.

        Returns:
            An initialised ``YOLO`` instance ready for inference.

        Raises:
            RuntimeError: If the model fails to load or the device
                placement fails.
        """
        device = cls._resolve_device()
        model_path = CONFIG.MODEL_PATH
        local = Path(model_path)

        if local.exists():
            logger.info(f"Loading model from local path: {model_path}")
        else:
            logger.info(f"Model not found locally – downloading: {model_path}")

        try:
            model = YOLO(model_path)
        except Exception as exc:
            logger.error(f"YOLO model load failed: {exc}")
            raise RuntimeError(
                f"Could not load YOLO model '{model_path}'.") from exc

        try:
            model.to(device)
        except Exception as exc:
            logger.warning(
                f"Could not move model to device '{device}': {exc}. "
                "Falling back to CPU."
            )
            model.to("cpu")
            device = "cpu"

        cls._validate(model)
        logger.info(f"Model ready | weights: {model_path} | device: {device}")
        return model

    # ── Internal helpers ──────────────────────────────────────────────────────

    @classmethod
    def _resolve_device(cls) -> str:
        """Resolve the target device string from config.

        Returns:
            ``"cpu"`` or a GPU index string such as ``"0"``.
        """
        if CONFIG.DEVICE != "auto":
            logger.info(f"Device override from config: {CONFIG.DEVICE}")
            return CONFIG.DEVICE

        if torch.cuda.is_available():
            device = "0"
            gpu_name = torch.cuda.get_device_name(0)
            logger.info(f"GPU detected: {gpu_name} – using CUDA device 0.")
        else:
            device = "cpu"
            logger.info("No CUDA GPU detected – using CPU.")

        return device

    @staticmethod
    def _validate(model: YOLO) -> None:
        """Run a basic sanity-check on the loaded model.

        Args:
            model: The loaded YOLO instance.

        Raises:
            RuntimeError: If the model has no detectable class names.
        """
        if not model.names:
            raise RuntimeError(
                "Loaded model has no class names – invalid weights.")

        expected_ids = set(CONFIG.VEHICLE_CLASS_MAPPING.keys())
        available_ids = set(model.names.keys())
        missing = expected_ids - available_ids

        if missing:
            logger.warning(
                f"Vehicle class IDs {missing} are not present in model's "
                f"class list. Check VEHICLE_CLASS_MAPPING in global_config.py."
            )
        else:
            logger.info("All configured vehicle class IDs found in model.")
