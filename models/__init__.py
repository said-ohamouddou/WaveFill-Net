"""Classification backbones (from LIDARLearn). A backbone whose CUDA extension is missing
is skipped with a warning instead of breaking the import."""
import warnings
from .build import build_model_from_cfg, MODELS


def _safe_import(module_path):
    """Import a model module, warn on failure (missing CUDA extension)."""
    try:
        __import__(module_path)
    except Exception as e:
        warnings.warn(
            f"Could not import {module_path}: {e.__class__.__name__}: {e}. "
            f"Install the required extension to use this model.",
            stacklevel=2,
        )


_safe_import("models.dgcnn.dgcnn")
_safe_import("models.pointnet.pointnet")
_safe_import("models.pointtransformerv2.pointtransformerv2")    # pointops

__all__ = ["MODELS", "build_model_from_cfg"]
