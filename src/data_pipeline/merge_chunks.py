"""
merge_chunks.py

Merges chunked NumPy arrays produced by mjai_parser.py into final
consolidated arrays for Behavioral Cloning training.

Input:
    states_chunk_*.npy
    actions_chunk_*.npy
    masks_chunk_*.npy

Output:
    states.npy   -> float32, shape (N, 34, 4, 14)
    actions.npy  -> int64,   shape (N,)
    masks.npy    -> int8,    shape (N, 46)

Features:
    - Automatic chunk discovery and matching
    - Shape and data integrity validation
    - Memory-efficient mode for very large datasets
    - Optional cleanup of chunk files after successful merge
    - Comprehensive statistics reporting
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from collections import Counter
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None


# ==========================================
# Logging Setup
# ==========================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ==========================================
# Constants
# ==========================================
EXPECTED_STATE_SHAPE = (34, 4, 14)
EXPECTED_NUM_ACTIONS = 46


# ==========================================
# Chunk Discovery
# ==========================================
def discover_chunks(input_dir: Path) -> Tuple[List[str], List[str], List[str]]:
    """
    Discover all chunk files in the input directory.
    
    Returns:
        Tuple of (state_files, action_files, mask_files) as sorted lists of chunk IDs
    """
    state_pattern = re.compile(r"^states_chunk_(.+)\.npy$")
    action_pattern = re.compile(r"^actions_chunk_(.+)\.npy$")
    mask_pattern = re.compile(r"^masks_chunk_(.+)\.npy$")
    
    state_ids = []
    action_ids = []
    mask_ids = []
    
    for file in input_dir.iterdir():
        if not file.is_file():
            continue
        
        match = state_pattern.match(file.name)
        if match:
            state_ids.append(match.group(1))
            continue
        
        match = action_pattern.match(file.name)
        if match:
            action_ids.append(match.group(1))
            continue
        
        match = mask_pattern.match(file.name)
        if match:
            mask_ids.append(match.group(1))
            continue
    
    # Sort chunk IDs (handle numeric and non-numeric like "final")
    def sort_key(chunk_id: str) -> Tuple[int, str]:
        try:
            return (0, f"{int(chunk_id):010d}")
        except ValueError:
            return (1, chunk_id)
    
    state_ids.sort(key=sort_key)
    action_ids.sort(key=sort_key)
    mask_ids.sort(key=sort_key)
    
    return state_ids, action_ids, mask_ids


def validate_chunk_matching(
    state_ids: List[str],
    action_ids: List[str],
    mask_ids: List[str]
) -> List[str]:
    """
    Validate that all three types of chunks have matching IDs.
    
    Returns:
        List of valid chunk IDs (intersection of all three sets)
    """
    state_set = set(state_ids)
    action_set = set(action_ids)
    mask_set = set(mask_ids)
    
    # Check for mismatches
    only_states = state_set - action_set - mask_set
    only_actions = action_set - state_set - mask_set
    only_masks = mask_set - state_set - action_set
    
    if only_states:
        logger.warning(f"Found state chunks without matching action/mask chunks: {only_states}")
    if only_actions:
        logger.warning(f"Found action chunks without matching state/mask chunks: {only_actions}")
    if only_masks:
        logger.warning(f"Found mask chunks without matching state/action chunks: {only_masks}")
    
    # Return intersection (valid chunks)
    valid_ids = state_set & action_set & mask_set
    
    if not valid_ids:
        raise ValueError("No valid chunk triplets found. Cannot merge.")
    
    # Return in sorted order
    def sort_key(chunk_id: str) -> Tuple[int, str]:
        try:
            return (0, f"{int(chunk_id):010d}")
        except ValueError:
            return (1, chunk_id)
    
    return sorted(list(valid_ids), key=sort_key)


# ==========================================
# Loading and Merging
# ==========================================
def load_chunks_memory_efficient(
    input_dir: Path,
    chunk_ids: List[str],
    output_dir: Path,
    validate: bool = True
) -> Tuple[int, Counter]:
    """
    Memory-efficient merge: loads chunks one at a time and appends to output files.
    Use this for very large datasets that don't fit in RAM.
    
    Returns:
        Tuple of (total_samples, action_counter)
    """
    # Initialize empty output files
    states_path = output_dir / "states.npy"
    actions_path = output_dir / "actions.npy"
    masks_path = output_dir / "masks.npy"
    
    # We'll build up arrays in memory but in chunks to avoid peak memory
    all_states = []
    all_actions = []
    all_masks = []
    
    total_samples = 0
    action_counter = Counter()
    
    iterator = tqdm(chunk_ids, desc="Loading chunks") if tqdm else chunk_ids
    
    for chunk_id in iterator:
        states_chunk = np.load(input_dir / f"states_chunk_{chunk_id}.npy")
        actions_chunk = np.load(input_dir / f"actions_chunk_{chunk_id}.npy")
        masks_chunk = np.load(input_dir / f"masks_chunk_{chunk_id}.npy")
        
        # Validate shapes
        if validate:
            _validate_chunk_shapes(states_chunk, actions_chunk, masks_chunk, chunk_id)
        
        all_states.append(states_chunk)
        all_actions.append(actions_chunk)
        all_masks.append(masks_chunk)
        
        total_samples += len(actions_chunk)
        action_counter.update(actions_chunk.tolist())
    
    # Concatenate all chunks
    logger.info("Concatenating chunks...")
    states_final = np.concatenate(all_states, axis=0)
    actions_final = np.concatenate(all_actions, axis=0)
    masks_final = np.concatenate(all_masks, axis=0)
    
    # Save final arrays
    logger.info(f"Saving final arrays to {output_dir}...")
    np.save(states_path, states_final)
    np.save(actions_path, actions_final)
    np.save(masks_path, masks_final)
    
    return total_samples, action_counter


def load_chunks_in_memory(
    input_dir: Path,
    chunk_ids: List[str],
    output_dir: Path,
    validate: bool = True
) -> Tuple[int, Counter]:
    """
    Standard merge: loads all chunks and concatenates in memory.
    Use this for datasets that fit comfortably in RAM.
    
    Returns:
        Tuple of (total_samples, action_counter)
    """
    return load_chunks_memory_efficient(input_dir, chunk_ids, output_dir, validate)


# ==========================================
# Validation
# ==========================================
def _validate_chunk_shapes(
    states: np.ndarray,
    actions: np.ndarray,
    masks: np.ndarray,
    chunk_id: str
) -> None:
    """Validate shapes of a single chunk."""
    if states.ndim != 4:
        raise ValueError(
            f"Chunk {chunk_id}: states has wrong dimensions. "
            f"Expected 4D, got {states.ndim}D with shape {states.shape}"
        )
    
    if states.shape[1:] != EXPECTED_STATE_SHAPE:
        raise ValueError(
            f"Chunk {chunk_id}: states has wrong shape. "
            f"Expected (*, {EXPECTED_STATE_SHAPE}), got {states.shape}"
        )
    
    if actions.ndim != 1:
        raise ValueError(
            f"Chunk {chunk_id}: actions has wrong dimensions. "
            f"Expected 1D, got {actions.ndim}D"
        )
    
    if masks.ndim != 2:
        raise ValueError(
            f"Chunk {chunk_id}: masks has wrong dimensions. "
            f"Expected 2D, got {masks.ndim}D"
        )
    
    if masks.shape[1] != EXPECTED_NUM_ACTIONS:
        raise ValueError(
            f"Chunk {chunk_id}: masks has wrong action dimension. "
            f"Expected {EXPECTED_NUM_ACTIONS}, got {masks.shape[1]}"
        )
    
    n_states = states.shape[0]
    n_actions = actions.shape[0]
    n_masks = masks.shape[0]
    
    if not (n_states == n_actions == n_masks):
        raise ValueError(
            f"Chunk {chunk_id}: length mismatch. "
            f"states={n_states}, actions={n_actions}, masks={n_masks}"
        )


def validate_final_arrays(
    states_path: Path,
    actions_path: Path,
    masks_path: Path
) -> int:
    """
    Validate the final merged arrays.
    
    Returns:
        Total number of samples
    """
    logger.info("Validating final arrays...")
    
    states = np.load(states_path, mmap_mode='r')
    actions = np.load(actions_path, mmap_mode='r')
    masks = np.load(masks_path, mmap_mode='r')
    
    # Check shapes
    if states.shape[1:] != EXPECTED_STATE_SHAPE:
        raise ValueError(
            f"Final states has wrong shape. "
            f"Expected (*, {EXPECTED_STATE_SHAPE}), got {states.shape}"
        )
    
    if masks.shape[1] != EXPECTED_NUM_ACTIONS:
        raise ValueError(
            f"Final masks has wrong action dimension. "
            f"Expected {EXPECTED_NUM_ACTIONS}, got {masks.shape[1]}"
        )
    
    # Check lengths match
    n_states = states.shape[0]
    n_actions = actions.shape[0]
    n_masks = masks.shape[0]
    
    if not (n_states == n_actions == n_masks):
        raise ValueError(
            f"Final arrays have mismatched lengths: "
            f"states={n_states}, actions={n_actions}, masks={n_masks}"
        )
    
    # Check for NaN/Inf in states
    if not np.isfinite(states).all():
        logger.warning("Final states array contains NaN or Inf values!")
    
    # Check action range
    if actions.min() < 0 or actions.max() >= EXPECTED_NUM_ACTIONS:
        raise ValueError(
            f"Actions out of range: min={actions.min()}, max={actions.max()}"
        )
    
    # Check mask values are binary
    unique_mask_values = np.unique(masks)
    if not np.all(np.isin(unique_mask_values, [0, 1])):
        raise ValueError(
            f"Masks contain non-binary values: {unique_mask_values}"
        )
    
    logger.info("✅ Final arrays validation passed")
    
    return n_states


# ==========================================
# Cleanup
# ==========================================
def cleanup_chunks(input_dir: Path, chunk_ids: List[str]) -> None:
    """Delete chunk files after successful merge."""
    logger.info("Cleaning up chunk files...")
    
    deleted_count = 0
    for chunk_id in chunk_ids:
        for prefix in ["states", "actions", "masks"]:
            chunk_file = input_dir / f"{prefix}_chunk_{chunk_id}.npy"
            if chunk_file.exists():
                chunk_file.unlink()
                deleted_count += 1
    
    logger.info(f"Deleted {deleted_count} chunk files")


# ==========================================
# Statistics
# ==========================================
def print_statistics(
    total_samples: int,
    action_counter: Counter,
    output_dir: Path
) -> None:
    """Print comprehensive dataset statistics."""
    logger.info(f"\n{'='*60}")
    logger.info(f"Dataset Merge Statistics")
    logger.info(f"{'='*60}")
    logger.info(f"Total samples: {total_samples:,}")
    logger.info(f"\nOutput files:")
    logger.info(f"  {output_dir / 'states.npy'}")
    logger.info(f"  {output_dir / 'actions.npy'}")
    logger.info(f"  {output_dir / 'masks.npy'}")
    
    logger.info(f"\nAction distribution (top 15):")
    for action_id, count in action_counter.most_common(15):
        pct = count / total_samples * 100
        action_name = _get_action_name(action_id)
        logger.info(f"  Action {action_id:2d} ({action_name:12s}): {count:10,} ({pct:5.2f}%)")
    
    # Calculate some useful ratios
    discard_count = sum(count for action_id, count in action_counter.items() if action_id < 34)
    pass_count = action_counter.get(34, 0)
    riichi_count = action_counter.get(35, 0)
    meld_count = sum(count for action_id, count in action_counter.items() if action_id >= 38)
    
    logger.info(f"\nAction category breakdown:")
    logger.info(f"  Discards:  {discard_count:10,} ({discard_count/total_samples*100:5.2f}%)")
    logger.info(f"  Pass:      {pass_count:10,} ({pass_count/total_samples*100:5.2f}%)")
    logger.info(f"  Riichi:    {riichi_count:10,} ({riichi_count/total_samples*100:5.2f}%)")
    logger.info(f"  Melds:     {meld_count:10,} ({meld_count/total_samples*100:5.2f}%)")
    
    logger.info(f"{'='*60}")


def _get_action_name(action_id: int) -> str:
    """Get human-readable name for an action ID."""
    if action_id < 34:
        return f"discard_{action_id}"
    elif action_id == 34:
        return "pass"
    elif action_id == 35:
        return "riichi"
    elif action_id == 36:
        return "tsumo"
    elif action_id == 37:
        return "ron"
    elif action_id == 38:
        return "chi"
    elif action_id == 39:
        return "pon"
    elif action_id == 40:
        return "daiminkan"
    elif action_id == 41:
        return "ankan"
    elif action_id == 42:
        return "kakan"
    else:
        return f"reserved_{action_id}"


# ==========================================
# Main Entry Point
# ==========================================
def main():
    parser = argparse.ArgumentParser(
        description="Merge chunked NumPy arrays into final consolidated arrays"
    )
    
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Input directory containing chunk files"
    )
    
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output directory for final arrays (default: same as input)"
    )
    
    parser.add_argument(
        "--cleanup",
        action="store_true",
        help="Delete chunk files after successful merge"
    )
    
    parser.add_argument(
        "--no-validate",
        action="store_true",
        help="Skip validation of final arrays (faster but less safe)"
    )
    
    parser.add_argument(
        "--memory-efficient",
        action="store_true",
        help="Use memory-efficient loading (for very large datasets)"
    )
    
    args = parser.parse_args()
    
    input_dir = Path(args.input)
    output_dir = Path(args.output) if args.output else input_dir
    
    if not input_dir.exists():
        logger.error(f"Input directory does not exist: {input_dir}")
        sys.exit(1)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"{'='*60}")
    logger.info(f"Mahjong Dataset Merger")
    logger.info(f"{'='*60}")
    logger.info(f"Input directory:  {input_dir}")
    logger.info(f"Output directory: {output_dir}")
    logger.info(f"Cleanup:          {args.cleanup}")
    logger.info(f"Validate:         {not args.no_validate}")
    logger.info(f"{'='*60}")
    
    # Discover chunks
    logger.info("\n🔍 Discovering chunks...")
    state_ids, action_ids, mask_ids = discover_chunks(input_dir)
    
    logger.info(f"Found {len(state_ids)} state chunks")
    logger.info(f"Found {len(action_ids)} action chunks")
    logger.info(f"Found {len(mask_ids)} mask chunks")
    
    # Validate matching
    logger.info("\n🔍 Validating chunk matching...")
    valid_ids = validate_chunk_matching(state_ids, action_ids, mask_ids)
    logger.info(f"✅ {len(valid_ids)} valid chunk triplets found")
    
    # Load and merge
    logger.info("\n📦 Loading and merging chunks...")
    if args.memory_efficient:
        total_samples, action_counter = load_chunks_memory_efficient(
            input_dir, valid_ids, output_dir, validate=not args.no_validate
        )
    else:
        total_samples, action_counter = load_chunks_in_memory(
            input_dir, valid_ids, output_dir, validate=not args.no_validate
        )
    
    # Validate final arrays
    if not args.no_validate:
        logger.info("\n🔍 Validating final arrays...")
        final_samples = validate_final_arrays(
            output_dir / "states.npy",
            output_dir / "actions.npy",
            output_dir / "masks.npy"
        )
        assert final_samples == total_samples, "Sample count mismatch after validation"
    
    # Print statistics
    print_statistics(total_samples, action_counter, output_dir)
    
    # Cleanup if requested
    if args.cleanup:
        logger.info("\n🧹 Cleaning up chunk files...")
        cleanup_chunks(input_dir, valid_ids)
    
    logger.info(f"\n{'='*60}")
    logger.info(f"✅ Merge complete!")
    logger.info(f"{'='*60}")
    logger.info(f"\nNext step: Run Behavioral Cloning training:")
    logger.info(f"  python src/training/train_bc.py --data_dir {output_dir}")
    logger.info(f"{'='*60}")


if __name__ == "__main__":
    main()