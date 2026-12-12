"""
dataset.py

PyTorch Dataset/DataLoader utilities for Behavioral Cloning on Riichi Mahjong logs.

Expected input files:
    states.npy   -> float32 array, shape (N, 34, 4, 32)
    actions.npy  -> int64 array,   shape (N,)
    masks.npy    -> int8 array,    shape (N, 46)

State Tensor Channel Layout (34 x 4 x 32):
    Channels  0-3:   Hand tiles
    Channels  4-7:   Visible discards
    Channels  8-11:  Exposed melds
    Channel   12:    Dora indicators
    Channel   13:    Riichi status
    Channels 14-17:  Response context
    Channels 18-22:  Game context
    Channels 23-25:  Red five tracking
    Channels 26-31:  Belief tracking (visible count, remaining prob,
                     genbutsu, suji, kabe, riichi danger)

Each sample returns:
    {
        "state": torch.FloatTensor[34, 4, 32],
        "action_mask": torch.Int8Tensor[46],
        "target_action": torch.LongTensor scalar
    }
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Literal, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, random_split


ValidationMode = Literal["none", "sample", "full"]


@dataclass(frozen=True)
class DatasetConfig:
    state_shape: Tuple[int, int, int] = (34, 4, 32)
    num_actions: int = 46
    mmap_mode: Optional[str] = "r"
    validation_mode: ValidationMode = "sample"
    validation_samples: int = 10_000
    filter_invalid: bool = False
    seed: int = 42


class MahjongBCDataset(Dataset):
    """Memory-efficient Behavioral Cloning dataset."""

    def __init__(
        self,
        states_path: str | os.PathLike,
        actions_path: str | os.PathLike,
        masks_path: str | os.PathLike,
        state_shape: Tuple[int, int, int] = (34, 4, 32),
        num_actions: int = 46,
        mmap_mode: Optional[str] = "r",
        validation_mode: ValidationMode = "sample",
        validation_samples: int = 10_000,
        filter_invalid: bool = False,
        seed: int = 42,
    ) -> None:
        super().__init__()

        self.states_path = Path(states_path)
        self.actions_path = Path(actions_path)
        self.masks_path = Path(masks_path)

        self.state_shape = tuple(state_shape)
        self.num_actions = int(num_actions)
        self.mmap_mode = mmap_mode
        self.validation_mode = validation_mode
        self.validation_samples = int(validation_samples)
        self.filter_invalid = bool(filter_invalid)
        self.seed = int(seed)

        self._check_files_exist()

        self.states = self._load_npy(self.states_path)
        self.actions = self._load_npy(self.actions_path)
        self.masks = self._load_npy(self.masks_path)

        self._check_shapes()

        self.num_samples = int(self.actions.shape[0])
        self.valid_indices: Optional[np.ndarray] = None

        if self.filter_invalid:
            self.valid_indices = self._build_valid_indices()
        elif self.validation_mode != "none":
            self._validate_or_raise()

    def _check_files_exist(self) -> None:
        for path in [self.states_path, self.actions_path, self.masks_path]:
            if not path.exists():
                raise FileNotFoundError(
                    f"Required dataset file does not exist: {path}\n"
                    f"Please run the MJAI/Tenhou parser first."
                )

    def _load_npy(self, path: Path) -> np.ndarray:
        try:
            return np.load(path, mmap_mode=self.mmap_mode, allow_pickle=False)
        except Exception as exc:
            raise RuntimeError(f"Failed to load NumPy file: {path}") from exc

    def _check_shapes(self) -> None:
        if self.states.ndim != 4:
            raise ValueError(
                f"states.npy must have 4 dimensions: (N, H, W, C). "
                f"Got shape {self.states.shape}."
            )

        if tuple(self.states.shape[1:]) != self.state_shape:
            raise ValueError(
                f"states.npy has wrong per-sample shape. "
                f"Expected {self.state_shape}, got {self.states.shape[1:]}."
            )

        if self.actions.ndim != 1:
            raise ValueError(
                f"actions.npy must have shape (N,). Got {self.actions.shape}."
            )

        if self.masks.ndim != 2:
            raise ValueError(
                f"masks.npy must have shape (N, num_actions). Got {self.masks.shape}."
            )

        if self.masks.shape[1] != self.num_actions:
            raise ValueError(
                f"masks.npy second dimension must be num_actions={self.num_actions}. "
                f"Got {self.masks.shape[1]}."
            )

        n_states = self.states.shape[0]
        n_actions = self.actions.shape[0]
        n_masks = self.masks.shape[0]

        if not (n_states == n_actions == n_masks):
            raise ValueError(
                f"Dataset length mismatch:\n"
                f"  states:  {n_states}\n"
                f"  actions: {n_actions}\n"
                f"  masks:   {n_masks}"
            )

    def __len__(self) -> int:
        if self.valid_indices is not None:
            return int(len(self.valid_indices))
        return self.num_samples

    def _real_index(self, idx: int) -> int:
        if idx < 0:
            idx = len(self) + idx

        if idx < 0 or idx >= len(self):
            raise IndexError(f"Dataset index out of range: {idx}")

        if self.valid_indices is not None:
            return int(self.valid_indices[idx])

        return int(idx)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        real_idx = self._real_index(idx)

        state = torch.tensor(self.states[real_idx], dtype=torch.float32)
        action_mask = torch.tensor(self.masks[real_idx], dtype=torch.int8)
        target_action = torch.tensor(self.actions[real_idx], dtype=torch.long)

        return {
            "state": state,
            "action_mask": action_mask,
            "target_action": target_action,
        }

    def _validate_or_raise(self) -> None:
        if self.validation_mode == "full":
            indices = np.arange(self.num_samples, dtype=np.int64)
        elif self.validation_mode == "sample":
            rng = np.random.default_rng(self.seed)
            size = min(self.validation_samples, self.num_samples)
            indices = rng.choice(self.num_samples, size=size, replace=False)
        else:
            return

        invalid = self._find_invalid_in_indices(indices)

        if invalid:
            preview = invalid[:10]
            raise ValueError(
                f"Dataset validation failed. Found {len(invalid)} invalid samples "
                f"in validation set. First invalid indices: {preview}"
            )

    def _build_valid_indices(self) -> np.ndarray:
        valid = np.ones(self.num_samples, dtype=bool)
        chunk_size = 4096

        for start in range(0, self.num_samples, chunk_size):
            end = min(start + chunk_size, self.num_samples)

            states_chunk = np.asarray(self.states[start:end])
            actions_chunk = np.asarray(self.actions[start:end])
            masks_chunk = np.asarray(self.masks[start:end])

            finite_state = np.isfinite(states_chunk).reshape(end - start, -1).all(axis=1)
            action_range = (actions_chunk >= 0) & (actions_chunk < self.num_actions)
            binary_mask = ((masks_chunk == 0) | (masks_chunk == 1)).all(axis=1)
            has_legal = masks_chunk.sum(axis=1) > 0

            safe_actions = np.clip(actions_chunk, 0, self.num_actions - 1)
            target_legal = masks_chunk[np.arange(end - start), safe_actions] == 1

            valid[start:end] = (
                finite_state & action_range & binary_mask & has_legal & target_legal
            )

        valid_indices = np.flatnonzero(valid)

        if len(valid_indices) == 0:
            raise ValueError("filter_invalid=True removed every sample.")

        removed = self.num_samples - len(valid_indices)
        if removed > 0:
            print(f"⚠️  MahjongBCDataset: filtered out {removed:,} invalid samples.")

        return valid_indices.astype(np.int64)

    def _find_invalid_in_indices(
        self,
        indices: Sequence[int],
        chunk_size: int = 2048,
    ) -> list[int]:
        invalid: list[int] = []

        for start in range(0, len(indices), chunk_size):
            idx_chunk = np.asarray(indices[start:start + chunk_size], dtype=np.int64)

            states_chunk = np.asarray(self.states[idx_chunk])
            actions_chunk = np.asarray(self.actions[idx_chunk])
            masks_chunk = np.asarray(self.masks[idx_chunk])

            finite_state = np.isfinite(states_chunk).reshape(len(idx_chunk), -1).all(axis=1)
            action_range = (actions_chunk >= 0) & (actions_chunk < self.num_actions)
            binary_mask = ((masks_chunk == 0) | (masks_chunk == 1)).all(axis=1)
            has_legal = masks_chunk.sum(axis=1) > 0

            safe_actions = np.clip(actions_chunk, 0, self.num_actions - 1)
            target_legal = masks_chunk[np.arange(len(idx_chunk)), safe_actions] == 1

            ok = finite_state & action_range & binary_mask & has_legal & target_legal

            for local_idx, is_ok in enumerate(ok):
                if not is_ok:
                    invalid.append(int(idx_chunk[local_idx]))

        return invalid

    def action_histogram(self, chunk_size: int = 8192) -> np.ndarray:
        hist = np.zeros(self.num_actions, dtype=np.int64)

        for start in range(0, len(self), chunk_size):
            end = min(start + chunk_size, len(self))

            if self.valid_indices is None:
                actions = np.asarray(self.actions[start:end])
            else:
                idx = self.valid_indices[start:end]
                actions = np.asarray(self.actions[idx])

            actions = actions.astype(np.int64)
            actions = actions[(actions >= 0) & (actions < self.num_actions)]
            np.add.at(hist, actions, 1)

        return hist

    def compute_class_weights(
        self,
        scheme: Literal["inverse_sqrt", "inverse"] = "inverse_sqrt",
        eps: float = 1e-8,
    ) -> torch.Tensor:
        hist = self.action_histogram().astype(np.float64)
        freq = hist + eps

        if scheme == "inverse":
            weights = 1.0 / freq
        elif scheme == "inverse_sqrt":
            weights = 1.0 / np.sqrt(freq)
        else:
            raise ValueError(f"Unknown class weight scheme: {scheme}")

        weights = weights / weights.mean()
        return torch.tensor(weights, dtype=torch.float32)


def build_bc_dataloaders(
    data_dir: str | os.PathLike,
    batch_size: int = 512,
    val_split: float = 0.1,
    num_workers: int = 4,
    pin_memory: bool = True,
    seed: int = 42,
    state_shape: Tuple[int, int, int] = (34, 4, 32),
    num_actions: int = 46,
    mmap_mode: Optional[str] = "r",
    validation_mode: ValidationMode = "sample",
    filter_invalid: bool = False,
) -> Tuple[DataLoader, DataLoader, MahjongBCDataset]:
    data_dir = Path(data_dir)

    dataset = MahjongBCDataset(
        states_path=data_dir / "states.npy",
        actions_path=data_dir / "actions.npy",
        masks_path=data_dir / "masks.npy",
        state_shape=state_shape,
        num_actions=num_actions,
        mmap_mode=mmap_mode,
        validation_mode=validation_mode,
        filter_invalid=filter_invalid,
        seed=seed,
    )

    if not (0.0 <= val_split < 1.0):
        raise ValueError(f"val_split must be in [0, 1). Got {val_split}.")

    val_size = int(len(dataset) * val_split)
    train_size = len(dataset) - val_size

    if train_size <= 0:
        raise ValueError("Training split is empty.")

    generator = torch.Generator().manual_seed(seed)

    if val_size > 0:
        train_dataset, val_dataset = random_split(
            dataset, [train_size, val_size], generator=generator,
        )
    else:
        train_dataset = dataset
        val_dataset = dataset

    persistent_workers = num_workers > 0

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        persistent_workers=persistent_workers,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        persistent_workers=persistent_workers,
    )

    return train_loader, val_loader, dataset


def _run_self_test() -> None:
    import tempfile

    print("🧪 Running MahjongBCDataset self-test...")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)

        n = 32
        states = np.random.randn(n, 34, 4, 32).astype(np.float32)
        actions = np.zeros(n, dtype=np.int64)
        masks = np.zeros(n, 46, dtype=np.int8)

        masks[:, 0] = 1

        np.save(tmp_path / "states.npy", states)
        np.save(tmp_path / "actions.npy", actions)
        np.save(tmp_path / "masks.npy", masks)

        dataset = MahjongBCDataset(
            states_path=tmp_path / "states.npy",
            actions_path=tmp_path / "actions.npy",
            masks_path=tmp_path / "masks.npy",
            validation_mode="full",
        )

        sample = dataset[0]
        assert sample["state"].shape == (34, 4, 32)
        assert sample["action_mask"].shape == (46,)
        assert sample["target_action"].shape == ()

        loader = DataLoader(dataset, batch_size=8, shuffle=True)
        batch = next(iter(loader))

        assert batch["state"].shape == (8, 34, 4, 32)
        assert batch["action_mask"].shape == (8, 46)
        assert batch["target_action"].shape == (8,)

    print("✅ Self-test passed.")


def _main() -> None:
    parser = argparse.ArgumentParser(description="Inspect Mahjong BC dataset.")
    parser.add_argument("--data_dir", type=str, default="./data/processed")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--validation_mode", type=str, default="sample",
                        choices=["none", "sample", "full"])
    parser.add_argument("--filter_invalid", action="store_true")
    parser.add_argument("--self_test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        _run_self_test()
        return

    data_dir = Path(args.data_dir)

    dataset = MahjongBCDataset(
        states_path=data_dir / "states.npy",
        actions_path=data_dir / "actions.npy",
        masks_path=data_dir / "masks.npy",
        validation_mode=args.validation_mode,
        filter_invalid=args.filter_invalid,
    )

    print("=" * 60)
    print("Mahjong BC Dataset")
    print("=" * 60)
    print(f"Samples: {len(dataset):,}")
    print(f"State shape: {dataset.state_shape}")
    print(f"Num actions: {dataset.num_actions}")

    sample = dataset[0]
    print("\nSingle sample:")
    print(f"  state:         {tuple(sample['state'].shape)} {sample['state'].dtype}")
    print(f"  action_mask:   {tuple(sample['action_mask'].shape)} {sample['action_mask'].dtype}")
    print(f"  target_action: {sample['target_action'].item()}")

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )

    batch = next(iter(loader))
    print("\nBatch:")
    print(f"  state:         {tuple(batch['state'].shape)} {batch['state'].dtype}")
    print(f"  action_mask:   {tuple(batch['action_mask'].shape)} {batch['action_mask'].dtype}")
    print(f"  target_action: {tuple(batch['target_action'].shape)} {batch['target_action'].dtype}")

    hist = dataset.action_histogram()
    print("\nTop 10 action frequencies:")
    top = np.argsort(hist)[::-1][:10]
    for action_id in top:
        print(f"  action {action_id:2d}: {hist[action_id]:,}")

    print("=" * 60)
    print("✅ Dataset inspection complete.")


if __name__ == "__main__":
    _main()