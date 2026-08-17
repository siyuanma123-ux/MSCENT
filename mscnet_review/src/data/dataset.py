"""Manifest-driven PyTorch Dataset for prostate mpMRI sequence completion.

The dataset reads a **CSV manifest** where each row describes one imaging
case.  Column names that map modality keys (``t2``, ``dwi``, ``adc``, …)
to NIfTI file paths are defined in the config under ``modality_columns``.

Per-case loading pipeline (inside ``__getitem__``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

1. **Resolve paths** for every required input modality and the target
   modality.  Raise a clear error if a required file is missing.
2. **Load each NIfTI** via SimpleITK → optionally resample to the
   target spacing → convert to NumPy ``[H, W, D]``.
3. **Normalise intensity** per-volume using the method specified in
   ``intensity_norm`` config.
4. **Add a channel dimension** → ``[1, H, W, D]`` for each volume.
5. **Stack input modalities** channel-wise → ``[C_in, H, W, D]``.
6. **Load masks** (prostate, lesion) if paths exist; otherwise fill
   with all-ones (prostate) / all-zeros (lesion) defaults.
7. **Apply MONAI transforms** (spatial augmentation, crop, pad).
8. **Return a dict** consumed by the training loop::

       {
           "input":          Tensor [C_in, H, W, D],
           "target":         Tensor [1, H, W, D],
           "prostate_mask":  Tensor [1, H, W, D],
           "lesion_mask":    Tensor [1, H, W, D],
           "metadata": {
               "case_id":   str,
               "ref_path":  str,  # path to first input NIfTI (for affine)
               ...                # any extra metadata columns
           },
       }

Typical instantiation (from the training script)::

    ds = ProstateMRIDataset(
        manifest_csv="data/manifests/train.csv",
        input_modalities=["t2", "dwi"],
        target_modality="adc",
        transform=build_train_transforms(cfg),
        cfg=cfg,
        data_root="/path/to/nifti_data",
    )
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

from src.data.preprocess_utils import load_and_preprocess_volume

logger = logging.getLogger(__name__)


# =========================================================================
#  Dataset
# =========================================================================


class ProstateMRIDataset(Dataset):
    """3-D prostate mpMRI dataset driven by a CSV manifest.

    Parameters
    ----------
    manifest_csv : str | Path
        Path to the CSV manifest file.
    input_modalities : Sequence[str]
        Modality keys to use as network input channels
        (e.g. ``["t2", "dwi"]``).
    target_modality : str
        Modality key for the regression target (e.g. ``"adc"``).
    transform : callable | None
        MONAI ``Compose`` (or any dict → dict callable).
    cfg : dict | None
        Fully merged configuration (data + training).
    data_root : str | Path | None
        Prepended to relative paths found in the manifest.
    include_masks : bool
        Whether to look for prostate / lesion masks.
    """

    def __init__(
        self,
        manifest_csv: str | Path,
        input_modalities: Sequence[str],
        target_modality: str,
        transform: Optional[Callable] = None,
        cfg: Optional[dict[str, Any]] = None,
        data_root: Optional[str | Path] = None,
        include_masks: bool = True,
    ) -> None:
        super().__init__()
        self.cfg = cfg or {}
        self.transform = transform
        self.include_masks = include_masks
        self.input_modalities = list(input_modalities)
        self.target_modality = target_modality
        self.data_root = Path(data_root) if data_root else None

        # --- column-name mapping from config ---------------------------------
        col_map: dict[str, str] = self.cfg.get("modality_columns", {})
        self._column_map = col_map

        # --- load manifest ---------------------------------------------------
        manifest_csv = Path(manifest_csv)
        if not manifest_csv.is_file():
            raise FileNotFoundError(f"Manifest CSV not found: {manifest_csv}")
        self.manifest = pd.read_csv(manifest_csv)
        logger.info(
            "Loaded manifest %s  (%d rows, %d columns)",
            manifest_csv, len(self.manifest), len(self.manifest.columns),
        )

        # --- validate required columns exist ---------------------------------
        self._validate_manifest()

        # --- intensity-normalisation config ----------------------------------
        norm_cfg: dict[str, Any] = self.cfg.get("intensity_norm", {})
        self._norm_method: str = norm_cfg.get("method", "percentile")
        self._lower_pct: float = norm_cfg.get("lower_percentile", 0.5)
        self._upper_pct: float = norm_cfg.get("upper_percentile", 99.5)

        # --- spacing ---------------------------------------------------------
        spacing_raw = self.cfg.get("spacing")
        self._target_spacing: Optional[tuple[float, float, float]] = None
        if spacing_raw is not None:
            self._target_spacing = tuple(float(s) for s in spacing_raw)  # type: ignore[assignment]

    # -----------------------------------------------------------------
    #  Column-name helper (public — used by inference.py)
    # -----------------------------------------------------------------

    def _col(self, modality: str) -> str:
        """Map a short modality key (e.g. ``"t2"``) to the CSV column name."""
        return self._column_map.get(modality, f"{modality}_path")

    # -----------------------------------------------------------------
    #  Path resolver (public — used by inference.py)
    # -----------------------------------------------------------------

    def _resolve(self, rel_path: str) -> Path:
        """Resolve a manifest path, prepending *data_root* if relative."""
        p = Path(rel_path)
        if not p.is_absolute() and self.data_root is not None:
            p = self.data_root / p
        return p

    # -----------------------------------------------------------------
    #  Manifest validation
    # -----------------------------------------------------------------

    def _validate_manifest(self) -> None:
        """Ensure required columns exist and drop rows with missing paths."""
        required_cols: list[str] = [
            self._col(m) for m in self.input_modalities
        ]
        required_cols.append(self._col(self.target_modality))

        missing_cols = [c for c in required_cols if c not in self.manifest.columns]
        if missing_cols:
            raise KeyError(
                f"Required column(s) missing from manifest: {missing_cols}. "
                f"Available columns: {list(self.manifest.columns)}"
            )

        n_before = len(self.manifest)
        self.manifest = self.manifest.dropna(subset=required_cols).reset_index(drop=True)
        n_dropped = n_before - len(self.manifest)
        if n_dropped > 0:
            logger.warning(
                "Dropped %d / %d rows with NaN in required modality columns",
                n_dropped, n_before,
            )
        if len(self.manifest) == 0:
            raise RuntimeError(
                "Manifest is empty after dropping rows with missing required modalities."
            )

    # -----------------------------------------------------------------
    #  Volume loading helpers
    # -----------------------------------------------------------------

    def _load_image(self, path: Path) -> tuple[np.ndarray, np.ndarray]:
        """Load a single image volume → ``([1, H, W, D], affine)``."""
        data, affine = load_and_preprocess_volume(
            path,
            target_spacing=self._target_spacing,
            norm_method=self._norm_method,
            lower_pct=self._lower_pct,
            upper_pct=self._upper_pct,
            is_mask=False,
        )
        return data[np.newaxis], affine  # add channel dim

    def _load_mask(self, path: Path) -> np.ndarray:
        """Load a binary mask → ``[1, H, W, D]``."""
        data, _ = load_and_preprocess_volume(
            path,
            target_spacing=self._target_spacing,
            is_mask=True,
        )
        return data[np.newaxis]

    # -----------------------------------------------------------------
    #  __len__ / __getitem__
    # -----------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.manifest)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.manifest.iloc[index]
        case_id = str(row.get("case_id", f"idx_{index}"))

        # === 1. Load input modalities and stack =============================
        input_volumes: list[np.ndarray] = []
        ref_affine: Optional[np.ndarray] = None
        ref_path_str: Optional[str] = None

        for mod in self.input_modalities:
            col = self._col(mod)
            fpath = self._resolve(str(row[col]))
            if not fpath.is_file():
                raise FileNotFoundError(
                    f"[{case_id}] Input modality '{mod}' file not found: {fpath}"
                )
            vol, affine = self._load_image(fpath)
            input_volumes.append(vol)
            if ref_affine is None:
                ref_affine = affine
                ref_path_str = str(fpath)

        # === 2. Load target modality ========================================
        target_col = self._col(self.target_modality)
        target_path = self._resolve(str(row[target_col]))
        if not target_path.is_file():
            raise FileNotFoundError(
                f"[{case_id}] Target modality '{self.target_modality}' file not found: {target_path}"
            )
        target_vol, _ = self._load_image(target_path)  # [1, H, W, D]

        # === 3. Align spatial shapes across modalities ======================
        all_vols = input_volumes + [target_vol]
        min_shape = tuple(
            min(v.shape[d + 1] for v in all_vols) for d in range(3)
        )
        input_volumes = [_match_spatial_shape(v, min_shape) for v in input_volumes]
        target_vol = _match_spatial_shape(target_vol, min_shape)

        input_tensor = np.concatenate(input_volumes, axis=0)  # [C_in, H, W, D]
        inp_spatial = input_tensor.shape[1:]

        # === 4. Load optional masks =========================================
        prostate_mask: np.ndarray
        lesion_mask: np.ndarray

        if self.include_masks:
            prostate_mask = self._try_load_mask(row, "prostate_mask", inp_spatial, default_value=1.0)
            lesion_mask = self._try_load_mask(row, "lesion_mask", inp_spatial, default_value=0.0)
        else:
            prostate_mask = np.ones((1, *inp_spatial), dtype=np.float32)
            lesion_mask = np.zeros((1, *inp_spatial), dtype=np.float32)

        # === 5. Build sample dict ===========================================
        sample: dict[str, Any] = {
            "input": input_tensor,
            "target": target_vol,
            "prostate_mask": prostate_mask,
            "lesion_mask": lesion_mask,
        }

        # === 6. Metadata (survives DataLoader collation) ====================
        metadata: dict[str, Any] = {
            "case_id": case_id,
            "ref_path": ref_path_str or "",
        }
        for meta_col in self.cfg.get("metadata_columns", []):
            if meta_col in self.manifest.columns:
                val = row.get(meta_col)
                metadata[meta_col] = "" if pd.isna(val) else str(val)
        sample["metadata"] = metadata

        # === 7. Apply transforms ============================================
        if self.transform is not None:
            sample = self.transform(sample)

        return sample

    # -----------------------------------------------------------------
    #  Mask loading with graceful fallback
    # -----------------------------------------------------------------

    def _try_load_mask(
        self,
        row: pd.Series,
        mask_key: str,
        spatial_shape: tuple[int, ...],
        default_value: float,
    ) -> np.ndarray:
        """Attempt to load a mask; return a constant array on failure.

        Parameters
        ----------
        row : pd.Series
            Current manifest row.
        mask_key : str
            Modality key, e.g. ``"prostate_mask"`` or ``"lesion_mask"``.
        spatial_shape : tuple
            ``(H, W, D)`` — used for the fallback constant array.
        default_value : float
            Fill value for the fallback (1.0 for prostate, 0.0 for lesion).

        Returns
        -------
        np.ndarray  ``[1, H, W, D]``
        """
        col = self._col(mask_key)
        if col not in self.manifest.columns:
            return np.full((1, *spatial_shape), default_value, dtype=np.float32)

        raw = row.get(col)
        if pd.isna(raw):
            return np.full((1, *spatial_shape), default_value, dtype=np.float32)

        fpath = self._resolve(str(raw))
        if not fpath.is_file():
            logger.debug(
                "Mask '%s' file not found for case, using default=%.0f: %s",
                mask_key, default_value, fpath,
            )
            return np.full((1, *spatial_shape), default_value, dtype=np.float32)

        mask = self._load_mask(fpath)

        # Ensure mask spatial shape matches (trim or pad to match images)
        mask_spatial = mask.shape[1:]
        if mask_spatial != spatial_shape:
            logger.warning(
                "Mask '%s' spatial shape %s differs from image %s — "
                "cropping/padding to match.",
                mask_key, mask_spatial, spatial_shape,
            )
            mask = _match_spatial_shape(mask, spatial_shape)

        return mask


# =========================================================================
#  DataLoader factory
# =========================================================================


def build_dataloader(
    dataset: Dataset,
    cfg: dict[str, Any],
    shuffle: bool = False,
    sampler: Optional[Any] = None,
) -> DataLoader:
    """Construct a ``DataLoader`` from configuration.

    Parameters
    ----------
    dataset : Dataset
    cfg : dict
        Reads ``training.batch_size``, ``num_workers``, ``pin_memory``.
    shuffle : bool
    sampler : optional
        If provided (e.g. ``DistributedSampler``), *shuffle* is ignored.

    Returns
    -------
    DataLoader
    """
    batch_size: int = cfg.get("training", {}).get("batch_size", 2)
    num_workers: int = cfg.get("num_workers", 4)
    pin_memory: bool = cfg.get("pin_memory", True)

    mp_context = "spawn" if num_workers > 0 and torch.cuda.device_count() > 1 else None

    if sampler is not None:
        return DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=True,
            multiprocessing_context=mp_context,
            persistent_workers=(num_workers > 0),
        )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=shuffle,
        multiprocessing_context=mp_context,
        persistent_workers=(num_workers > 0),
    )


# =========================================================================
#  Internal spatial-shape helper
# =========================================================================


def _match_spatial_shape(
    volume: np.ndarray,
    target_shape: tuple[int, ...],
) -> np.ndarray:
    """Crop or zero-pad *volume* so its spatial dims equal *target_shape*.

    *volume* is expected to have shape ``[C, H, W, D]``.
    """
    result = np.zeros(
        (volume.shape[0], *target_shape), dtype=volume.dtype,
    )
    slices_src: list[slice] = [slice(None)]  # channel
    slices_dst: list[slice] = [slice(None)]
    for dim in range(len(target_shape)):
        src_size = volume.shape[dim + 1]
        dst_size = target_shape[dim]
        copy_size = min(src_size, dst_size)
        src_start = (src_size - copy_size) // 2
        dst_start = (dst_size - copy_size) // 2
        slices_src.append(slice(src_start, src_start + copy_size))
        slices_dst.append(slice(dst_start, dst_start + copy_size))
    result[tuple(slices_dst)] = volume[tuple(slices_src)]
    return result
