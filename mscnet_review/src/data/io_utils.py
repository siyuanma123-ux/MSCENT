"""Low-level NIfTI I/O and spatial sanity-check helpers.

Every function is a thin, well-guarded wrapper around **nibabel** or
**SimpleITK** so that the rest of the codebase never calls either library
directly.

Public API consumed by other modules
-------------------------------------

* :func:`load_nifti_nibabel` – dataset loading (returns ndarray + affine + header)
* :func:`load_nifti_sitk`    – SimpleITK image (preserves full spatial metadata)
* :func:`save_nifti`         – inference output
* :func:`get_nifti_shape`    – quick shape probe without full load
* :func:`get_nifti_spacing`  – voxel spacing from header
* :func:`get_nifti_affine`   – 4×4 affine from header
* :func:`get_nifti_metadata` – combined spatial summary
* :func:`check_shapes_match` – cross-modality spatial compatibility
* :func:`check_affines_close`– cross-modality affine compatibility
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import nibabel as nib
import SimpleITK as sitk

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
#  nibabel helpers
# ---------------------------------------------------------------------------


def load_nifti_nibabel(
    path: str | Path,
) -> tuple[np.ndarray, np.ndarray, nib.Nifti1Header]:
    """Load a NIfTI file via nibabel.

    Parameters
    ----------
    path : str | Path
        Path to ``.nii`` or ``.nii.gz``.

    Returns
    -------
    data : np.ndarray
        Volume data with original dtype (usually float32 or int16).
    affine : np.ndarray
        4 × 4 affine matrix mapping voxel indices → scanner RAS mm.
    header : nib.Nifti1Header
        Full NIfTI-1 header.

    Raises
    ------
    FileNotFoundError
        If *path* does not exist.
    RuntimeError
        If nibabel cannot parse the file.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"NIfTI file not found: {path}")
    try:
        img = nib.load(str(path))
    except Exception as exc:
        raise RuntimeError(f"Failed to read NIfTI with nibabel: {path} — {exc}") from exc
    data = np.asarray(img.dataobj)
    return data, img.affine.copy(), img.header


def save_nifti(
    data: np.ndarray,
    affine: np.ndarray,
    path: str | Path,
    dtype: Optional[np.dtype] = None,
) -> None:
    """Save a NumPy array as a NIfTI file.

    Parameters
    ----------
    data : np.ndarray
        Volume (any dimensionality).
    affine : np.ndarray
        4 × 4 affine.
    path : str | Path
        Destination (``.nii.gz`` recommended).
    dtype : np.dtype | None
        If given, *data* is cast before writing.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if dtype is not None:
        data = data.astype(dtype)
    img = nib.Nifti1Image(data, affine)
    nib.save(img, str(path))
    logger.debug("Saved NIfTI → %s  shape=%s  dtype=%s", path, data.shape, data.dtype)


# ---------------------------------------------------------------------------
#  SimpleITK helpers
# ---------------------------------------------------------------------------


def load_nifti_sitk(path: str | Path) -> sitk.Image:
    """Load a NIfTI via SimpleITK (preserves origin / direction / spacing).

    Parameters
    ----------
    path : str | Path

    Returns
    -------
    sitk.Image
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"NIfTI file not found: {path}")
    try:
        return sitk.ReadImage(str(path))
    except Exception as exc:
        raise RuntimeError(f"SimpleITK failed to read: {path} — {exc}") from exc


def sitk_to_numpy(image: sitk.Image) -> tuple[np.ndarray, np.ndarray]:
    """Convert a SimpleITK image to a NumPy array + 4 × 4 affine.

    SimpleITK uses ``(x, y, z)`` ordering while NumPy arrays are indexed
    ``(i, j, k)``.  The returned array has axes in ``(i, j, k)`` order—
    matching nibabel conventions—so callers can treat it the same way
    regardless of which loader was used.

    Parameters
    ----------
    image : sitk.Image

    Returns
    -------
    data : np.ndarray   ``(i, j, k)`` — same as nibabel
    affine : np.ndarray  4 × 4 float64
    """
    data = sitk.GetArrayFromImage(image)  # (z, y, x)
    data = np.transpose(data, (2, 1, 0))  # → (x, y, z)  i.e. (i, j, k)

    spacing = np.array(image.GetSpacing(), dtype=np.float64)  # (sx, sy, sz)
    origin = np.array(image.GetOrigin(), dtype=np.float64)
    direction = np.array(image.GetDirection(), dtype=np.float64).reshape(3, 3)

    affine = np.eye(4, dtype=np.float64)
    affine[:3, :3] = direction @ np.diag(spacing)
    affine[:3, 3] = origin
    return data, affine


# ---------------------------------------------------------------------------
#  Quick metadata probes (header-only, no full array load)
# ---------------------------------------------------------------------------


def get_nifti_shape(path: str | Path) -> tuple[int, ...]:
    """Return spatial shape without loading full voxel data."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"NIfTI file not found: {path}")
    proxy = nib.load(str(path))
    return tuple(int(d) for d in proxy.shape[:3])


def get_nifti_spacing(path: str | Path) -> np.ndarray:
    """Return voxel spacing ``(sx, sy, sz)`` in mm from the NIfTI header."""
    proxy = nib.load(str(path))
    zooms = proxy.header.get_zooms()
    return np.array(zooms[:3], dtype=np.float64)


def get_nifti_affine(path: str | Path) -> np.ndarray:
    """Return the 4 × 4 affine from a NIfTI header."""
    proxy = nib.load(str(path))
    return proxy.affine.copy()


def get_nifti_metadata(path: str | Path) -> dict:
    """Return a summary dict with shape, spacing, origin, and direction.

    Useful for logging and sanity-check reports.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"NIfTI file not found: {path}")
    proxy = nib.load(str(path))
    affine = proxy.affine
    shape = tuple(int(d) for d in proxy.shape[:3])
    spacing = np.array(proxy.header.get_zooms()[:3], dtype=np.float64)
    origin = affine[:3, 3].copy()
    return {
        "path": str(path),
        "shape": shape,
        "spacing": tuple(float(s) for s in spacing),
        "origin": tuple(float(o) for o in origin),
        "dtype": str(proxy.get_data_dtype()),
    }


# ---------------------------------------------------------------------------
#  Cross-modality spatial compatibility checks
# ---------------------------------------------------------------------------


def check_shapes_match(
    paths: list[str | Path],
    tolerance_voxels: int = 2,
) -> bool:
    """Verify that all NIfTI volumes share a compatible spatial shape.

    Parameters
    ----------
    paths : list[str | Path]
        Paths to NIfTI files.
    tolerance_voxels : int
        Max allowed difference per spatial dimension (accounts for
        minor rounding after resampling).

    Returns
    -------
    bool
        ``True`` if shapes are within tolerance.
    """
    if len(paths) < 2:
        return True
    shapes = [get_nifti_shape(p) for p in paths]
    ref = shapes[0]
    for idx, s in enumerate(shapes[1:], start=1):
        if len(s) != len(ref):
            logger.warning(
                "Dimensionality mismatch: %s has %dD, reference has %dD",
                paths[idx], len(s), len(ref),
            )
            return False
        for dim, (a, b) in enumerate(zip(ref, s)):
            if abs(a - b) > tolerance_voxels:
                logger.warning(
                    "Shape mismatch dim %d: %s has %d vs reference %d (tol=%d) — files: %s vs %s",
                    dim, paths[idx], b, a, tolerance_voxels, paths[0], paths[idx],
                )
                return False
    return True


def check_affines_close(
    paths: list[str | Path],
    atol_mm: float = 1.0,
) -> bool:
    """Check that all volumes share approximately the same affine.

    Compares the origin column and the direction/spacing columns of the
    4 × 4 affine with an absolute tolerance.

    Parameters
    ----------
    paths : list[str | Path]
    atol_mm : float
        Absolute tolerance in mm for affine element comparison.

    Returns
    -------
    bool
    """
    if len(paths) < 2:
        return True
    affines = [get_nifti_affine(p) for p in paths]
    ref = affines[0]
    for idx, aff in enumerate(affines[1:], start=1):
        if not np.allclose(ref, aff, atol=atol_mm):
            logger.warning(
                "Affine mismatch between %s and %s (atol=%.2f mm). "
                "Max element diff = %.4f",
                paths[0], paths[idx], atol_mm,
                float(np.max(np.abs(ref - aff))),
            )
            return False
    return True
