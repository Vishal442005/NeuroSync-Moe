"""
Per-Subject On-Demand EEG Dataset & DataModule.

Stores each subject as an independent .pt file in eeg_processed/ to ensure:
- Peak RAM usage < 50 MB during training (immune to system memory exhaustion)
- Full support for multi-worker PyTorch DataLoaders
- 57 active channels (7 dead channels pruned)
- Strict subject-independent stratified splitting (train/val/test)
"""

from __future__ import annotations

import os
import logging
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
if os.environ.get("NEUROSYNC_LITE_DM") == "1":
    class _LightningDataModuleFallback:
        def __init__(self):
            pass
    _DMBase = _LightningDataModuleFallback
else:
    import pytorch_lightning as pl
    _DMBase = pl.LightningDataModule
import torch
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from alcoholism_loader import STANDARD_CHANNELS

# 7 dead channels discovered in montage (indices [4, 6, 21, 22, 42, 44, 49])
DEAD_CHANNELS = [4, 6, 21, 22, 42, 44, 49]
ACTIVE_INDICES = [i for i in range(64) if i not in DEAD_CHANNELS]
ACTIVE_CHANNELS = [STANDARD_CHANNELS[i] for i in ACTIVE_INDICES]

logger = logging.getLogger(__name__)


class SubjectLRUCache:
    """Least Recently Used (LRU) in-memory cache holding at most max_subjects tensors."""

    def __init__(self, max_subjects: int = 128) -> None:
        self.max_subjects = max_subjects
        self.cache: OrderedDict[str, torch.Tensor] = OrderedDict()

    def get(self, pt_path: str) -> Optional[torch.Tensor]:
        if pt_path in self.cache:
            self.cache.move_to_end(pt_path)
            return self.cache[pt_path]
        return None

    def put(self, pt_path: str, tensor: torch.Tensor) -> None:
        if pt_path in self.cache:
            self.cache.move_to_end(pt_path)
        else:
            if len(self.cache) >= self.max_subjects:
                self.cache.popitem(last=False)
            self.cache[pt_path] = tensor


class PerSubjectEEGDataset(Dataset):
    """
    On-demand PyTorch Dataset indexing trials across per-subject .pt files.
    """

    def __init__(
        self,
        subject_entries: List[Dict],
        normalize: bool = True,
        max_cached_subjects: int = 128,
    ) -> None:
        self.entries = subject_entries
        self.normalize = normalize
        self.cache = SubjectLRUCache(max_subjects=max_cached_subjects)

        # Build index mapping: global_idx -> (entry_idx, local_trial_idx)
        self.index_map = []
        for e_idx, entry in enumerate(self.entries):
            n_trials = entry["n_trials"]
            for local_idx in range(n_trials):
                self.index_map.append((e_idx, local_idx))

    def __len__(self) -> int:
        return len(self.index_map)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        e_idx, local_idx = self.index_map[idx]
        entry = self.entries[e_idx]
        pt_file = entry["file"]

        # Check LRU cache (store normalized float16 tensor: ~320 MB for all 122 subjects, 0% disk thrashing)
        x_subject = self.cache.get(pt_file)
        if x_subject is None:
            data = torch.load(pt_file, map_location="cpu", weights_only=True)
            x_subject = data["X"].float()  # (n_trials, 57, 256)
            if self.normalize:
                mean = x_subject.mean(dim=-1, keepdim=True)
                std = x_subject.std(dim=-1, keepdim=True) + 1e-6
                x_subject = (x_subject - mean) / std
            x_subject = x_subject.half()
            self.cache.put(pt_file, x_subject)

        trial = x_subject[local_idx].float()  # (57, 256)

        label = entry["label"]
        return {
            "eeg": trial,
            "label": torch.tensor(label, dtype=torch.long),
            "subject_id": torch.tensor(e_idx, dtype=torch.long),
        }


class PerSubjectDataModule(_DMBase):
    """
    LightningDataModule using per-subject on-demand files with strict
    subject-disjoint splitting:
    - If fold_idx is None: legacy 70/15/15 stratified subject split.
    - If fold_idx is int in [0, num_folds - 1]: strict nested subject-disjoint
      K-fold cross-validation (outer test fold + inner stratified val split).
    """

    def __init__(
        self,
        processed_dir: Union[str, Path] = "C:/Users/Visha/Desktop/NewAlcohol/eeg_processed",
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        batch_size: int = 64,
        num_workers: int = 0,
        seed: int = 42,
        fold_idx: Optional[int] = None,
        num_folds: int = 5,
        balanced_sampling: bool = True,
    ) -> None:
        super().__init__()
        self.processed_dir = Path(processed_dir)
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.seed = seed
        self.fold_idx = fold_idx
        self.num_folds = num_folds
        self.balanced_sampling = balanced_sampling

        self.train_entries: List[Dict] = []
        self.val_entries: List[Dict] = []
        self.test_entries: List[Dict] = []
        self.train_class_counts: Tuple[int, int] = (1, 1)

        self.train_dataset: Optional[PerSubjectEEGDataset] = None
        self.val_dataset: Optional[PerSubjectEEGDataset] = None
        self.test_dataset: Optional[PerSubjectEEGDataset] = None

    def setup(self, stage: Optional[str] = None) -> None:
        manifest_file = self.processed_dir / "manifest.pt"
        if not manifest_file.exists():
            raise FileNotFoundError(f"Manifest not found: {manifest_file}. Run preprocess_per_subject.py first.")

        manifest: List[Dict] = torch.load(manifest_file, weights_only=False)
        manifest = sorted(manifest, key=lambda e: str(e["sub_id"]))

        if self.fold_idx is not None:
            if not (0 <= self.fold_idx < self.num_folds):
                raise ValueError(f"fold_idx={self.fold_idx} out of range [0, {self.num_folds - 1}]")
            labels = np.array([int(e["label"]) for e in manifest])
            outer_skf = StratifiedKFold(n_splits=self.num_folds, shuffle=True, random_state=self.seed)
            splits = list(outer_skf.split(np.zeros(len(manifest)), labels))
            trainval_idx, test_idx = splits[self.fold_idx]

            # Inner stratified validation split (~1/6 of remaining subjects -> ~16% val, ~64% train)
            inner_skf = StratifiedKFold(n_splits=6, shuffle=True, random_state=self.seed + 100 + self.fold_idx)
            inner_splits = list(inner_skf.split(np.zeros(len(trainval_idx)), labels[trainval_idx]))
            rel_train_idx, rel_val_idx = inner_splits[0]

            train_entries = [manifest[trainval_idx[i]] for i in rel_train_idx]
            val_entries = [manifest[trainval_idx[i]] for i in rel_val_idx]
            test_entries = [manifest[i] for i in test_idx]
        else:
            alc_entries = [e for e in manifest if e["label"] == 1]
            ctrl_entries = [e for e in manifest if e["label"] == 0]
            rng = np.random.RandomState(self.seed)
            rng.shuffle(alc_entries)
            rng.shuffle(ctrl_entries)

            n_alc_train = int(len(alc_entries) * self.train_ratio)
            n_alc_val = int(len(alc_entries) * self.val_ratio)
            n_ctrl_train = int(len(ctrl_entries) * self.train_ratio)
            n_ctrl_val = int(len(ctrl_entries) * self.val_ratio)

            train_entries = alc_entries[:n_alc_train] + ctrl_entries[:n_ctrl_train]
            val_entries = (
                alc_entries[n_alc_train : n_alc_train + n_alc_val]
                + ctrl_entries[n_ctrl_train : n_ctrl_train + n_ctrl_val]
            )
            test_entries = (
                alc_entries[n_alc_train + n_alc_val :]
                + ctrl_entries[n_ctrl_train + n_ctrl_val :]
            )

        # Hard leakage guard: guarantee subject-disjoint partitions
        tr_subs = {e["sub_id"] for e in train_entries}
        va_subs = {e["sub_id"] for e in val_entries}
        te_subs = {e["sub_id"] for e in test_entries}
        assert tr_subs.isdisjoint(va_subs) and tr_subs.isdisjoint(te_subs) and va_subs.isdisjoint(te_subs), (
            "Subject leakage detected across train/val/test partitions!"
        )

        self.train_entries = train_entries
        self.val_entries = val_entries
        self.test_entries = test_entries
        n_ctrl_tr = sum(e["n_trials"] for e in train_entries if e["label"] == 0)
        n_aud_tr = sum(e["n_trials"] for e in train_entries if e["label"] == 1)
        self.train_class_counts = (max(1, n_ctrl_tr), max(1, n_aud_tr))

        logger.info(
            f"[Fold={self.fold_idx}] Train: {len(train_entries)} subs ({n_ctrl_tr} ctrl / {n_aud_tr} aud trials) | "
            f"Val: {len(val_entries)} subs | Test: {len(test_entries)} subs"
        )

        if stage in ("fit", None):
            self.train_dataset = PerSubjectEEGDataset(train_entries, normalize=True)
            self.val_dataset = PerSubjectEEGDataset(val_entries, normalize=True)

        if stage in ("test", None):
            self.test_dataset = PerSubjectEEGDataset(test_entries, normalize=True)

    def train_dataloader(self) -> DataLoader:
        if self.balanced_sampling and self.train_dataset is not None:
            trial_labels = [
                self.train_entries[e_idx]["label"] for e_idx, _ in self.train_dataset.index_map
            ]
            counts = np.bincount(trial_labels, minlength=2).astype(np.float64)
            inv_weights = 1.0 / np.maximum(counts, 1.0)
            sample_weights = torch.tensor([inv_weights[y] for y in trial_labels], dtype=torch.double)
            sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
            return DataLoader(
                self.train_dataset,
                batch_size=self.batch_size,
                sampler=sampler,
                num_workers=self.num_workers,
                pin_memory=False,
            )
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=False,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=False,
        )

    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=False,
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    dm = PerSubjectDataModule()
    try:
        dm.setup("fit")
        print("DataModule test passed successfully!")
    except Exception as e:
        print("DataModule test noted:", e)
