"""
mjai_parser.py (v6 - Belief Tracking)

Enhanced parser with:
    - Proper priority resolution (Ron > Pon > Chi)
    - Multi-player response buffering
    - Game context channels (honba, kyotaku, wall, seat, wind)
    - Red five (akadora) tracking
    - Rank-aware filtering (only process high-dan games)
    - Belief state tracking (genbutsu, suji, kabe, riichi danger)

Output:
    states.npy   -> float32, shape (N, 34, 4, 32)
    actions.npy  -> int64,   shape (N,)
    masks.npy    -> int8,    shape (N, 46)

State Tensor Channel Layout (34 x 4 x 32):
    Channels  0-3:   Hand tiles
    Channels  4-7:   Visible discards
    Channels  8-11:  Exposed melds
    Channel   12:    Dora indicators
    Channel   13:    Riichi status
    Channels 14-17:  Response context
    Channels 18-22:  Game context
    Channels 23-25:  Red five tracking
    Channels 26-31:  Belief tracking
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from src.env.shanten import ShantenCalculator
from src.env.belief_tracker import BeliefTracker
from src.data_pipeline.rank_filter import RankFilter, RankConfig, string_to_rank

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
NUM_TILE_TYPES = 34
NUM_SUIT_TILES = 27
NUM_ACTIONS = 46
NUM_CHANNELS = 32
STATE_SHAPE = (NUM_TILE_TYPES, 4, NUM_CHANNELS)

ACT_DISCARD_START = 0
ACT_DISCARD_END = 33
ACT_PASS = 34
ACT_RIICHI = 35
ACT_TSUMO = 36
ACT_RON = 37
ACT_CHI = 38
ACT_PON = 39
ACT_DAIMINKAN = 40
ACT_ANKAN = 41
ACT_KAKAN = 42

PRIORITY_RON = 3
PRIORITY_PON_KAN = 2
PRIORITY_CHI = 1
PRIORITY_PASS = 0

RED_FIVE_MAN = 0
RED_FIVE_PIN = 1
RED_FIVE_SOU = 2


# ==========================================
# Tile Encoding
# ==========================================
def build_tile_map() -> Dict[str, int]:
    mapping = {}
    idx = 0
    for suit in ['m', 'p', 's']:
        for num in range(1, 10):
            mapping[f"{num}{suit}"] = idx
            idx += 1
    for wind in ['E', 'S', 'W', 'N']:
        mapping[wind] = idx
        idx += 1
    for dragon in ['P', 'F', 'C']:
        mapping[dragon] = idx
        idx += 1
    mapping['5mr'] = mapping['5m']
    mapping['5pr'] = mapping['5p']
    mapping['5sr'] = mapping['5s']
    return mapping


TILE_MAP = build_tile_map()


def tile_to_id(tile_str: str) -> int:
    if tile_str not in TILE_MAP:
        raise ValueError(f"Unknown tile: {tile_str}")
    return TILE_MAP[tile_str]


def is_red_five(tile_str: str) -> bool:
    return tile_str in ('5mr', '5pr', '5sr')


def red_five_index(tile_str: str) -> int:
    if tile_str == '5mr':
        return RED_FIVE_MAN
    elif tile_str == '5pr':
        return RED_FIVE_PIN
    elif tile_str == '5sr':
        return RED_FIVE_SOU
    else:
        raise ValueError(f"Not a red five: {tile_str}")


def tile_id_to_red_five_index(tile_id: int) -> int:
    if tile_id == 4:
        return RED_FIVE_MAN
    elif tile_id == 13:
        return RED_FIVE_PIN
    elif tile_id == 22:
        return RED_FIVE_SOU
    return -1


# ==========================================
# Response Data Structure
# ==========================================
@dataclass
class PendingResponse:
    actor: int
    state_tensor: np.ndarray
    action_mask: np.ndarray
    response_priority: int
    has_ron: bool = False
    has_pon: bool = False
    has_chi: bool = False


# ==========================================
# Game State Tracking
# ==========================================
@dataclass
class GameState:
    hands: List[List[int]] = field(default_factory=lambda: [[] for _ in range(4)])
    rivers: List[List[int]] = field(default_factory=lambda: [[] for _ in range(4)])
    melds: List[List[List[int]]] = field(default_factory=lambda: [[] for _ in range(4)])
    dora_indicators: List[int] = field(default_factory=list)
    riichi: List[bool] = field(default_factory=lambda: [False] * 4)
    furiten_tiles: List[Set[int]] = field(default_factory=lambda: [set() for _ in range(4)])
    red_fives_held: List[List[bool]] = field(
        default_factory=lambda: [[False, False, False] for _ in range(4)]
    )

    oya: int = 0
    bakaze: int = 27
    honba: int = 0
    kyotaku: int = 0
    wall_remaining: int = 70

    # Belief tracking (NEW)
    belief_tracker: BeliefTracker = field(default_factory=BeliefTracker)

    pending_actor: int = -1
    pending_phase: str = ""

    pending_responses: Dict[int, PendingResponse] = field(default_factory=dict)
    pending_last_discard: int = -1
    pending_last_discard_actor: int = -1
    response_resolution_order: List[int] = field(default_factory=list)

    def reset(self) -> None:
        self.hands = [[] for _ in range(4)]
        self.rivers = [[] for _ in range(4)]
        self.melds = [[] for _ in range(4)]
        self.dora_indicators = []
        self.riichi = [False] * 4
        self.furiten_tiles = [set() for _ in range(4)]
        self.red_fives_held = [[False, False, False] for _ in range(4)]
        self.oya = 0
        self.bakaze = 27
        self.honba = 0
        self.kyotaku = 0
        self.wall_remaining = 70
        self.belief_tracker.reset()
        self.pending_actor = -1
        self.pending_phase = ""
        self.pending_responses = {}
        self.pending_last_discard = -1
        self.pending_last_discard_actor = -1
        self.response_resolution_order = []

    def add_tile_to_hand(self, player: int, tile_id: int, tile_str: str) -> None:
        self.hands[player].append(tile_id)
        if is_red_five(tile_str):
            red_idx = red_five_index(tile_str)
            self.red_fives_held[player][red_idx] = True

    def remove_tile_from_hand(self, player: int, tile_id: int,
                              tile_str: Optional[str] = None) -> None:
        if tile_id in self.hands[player]:
            self.hands[player].remove(tile_id)
            if tile_str and is_red_five(tile_str):
                red_idx = red_five_index(tile_str)
                self.red_fives_held[player][red_idx] = False

    def build_state_tensor(
        self,
        actor: int,
        is_response_phase: bool = False,
        last_discard: int = -1,
        discarder: int = -1,
    ) -> np.ndarray:
        tensor = np.zeros(STATE_SHAPE, dtype=np.float32)

        # Channels 0-3: Hand tiles
        hand_counts = np.zeros(NUM_TILE_TYPES, dtype=int)
        for tile_id in self.hands[actor]:
            hand_counts[tile_id] += 1
        for tile_id in range(NUM_TILE_TYPES):
            for copy_idx in range(min(hand_counts[tile_id], 4)):
                tensor[tile_id, copy_idx, 0] = 1.0

        # Channels 4-7: Visible discards
        discard_counts = np.zeros(NUM_TILE_TYPES, dtype=int)
        for river in self.rivers:
            for tile_id in river:
                discard_counts[tile_id] += 1
        for tile_id in range(NUM_TILE_TYPES):
            for copy_idx in range(min(discard_counts[tile_id], 4)):
                tensor[tile_id, copy_idx, 4] = 1.0

        # Channels 8-11: Exposed melds
        meld_counts = np.zeros(NUM_TILE_TYPES, dtype=int)
        for meld_list in self.melds:
            for meld in meld_list:
                for tile_id in meld:
                    meld_counts[tile_id] += 1
        for tile_id in range(NUM_TILE_TYPES):
            for copy_idx in range(min(meld_counts[tile_id], 4)):
                tensor[tile_id, copy_idx, 8] = 1.0

        # Channel 12: Dora indicators
        dora_counts = np.zeros(NUM_TILE_TYPES, dtype=int)
        for tile_id in self.dora_indicators:
            dora_counts[tile_id] += 1
        for tile_id in range(NUM_TILE_TYPES):
            for copy_idx in range(min(dora_counts[tile_id], 4)):
                tensor[tile_id, copy_idx, 12] = 1.0

        # Channel 13: Riichi status
        if any(self.riichi):
            tensor[:, :, 13] = 1.0

        # Channels 14-17: Response context
        if last_discard >= 0:
            tensor[last_discard, :, 14] = 1.0
        if discarder >= 0:
            tensor[:, :, 15] = (discarder + 1) * 0.25
        if discarder >= 0 and discarder != actor:
            distance = (actor - discarder) % 4
            tensor[:, :, 16] = distance / 3.0
        if is_response_phase:
            tensor[:, :, 17] = 1.0

        # Channels 18-22: Game context
        tensor[:, :, 18] = min(self.honba, 5) / 5.0
        tensor[:, :, 19] = min(self.kyotaku, 5) / 5.0
        tensor[:, :, 20] = self.wall_remaining / 70.0
        tensor[:, :, 21] = actor / 3.0
        tensor[:, :, 22] = 1.0 if self.bakaze == 28 else 0.0

        # Channels 23-25: Red five tracking
        if self.red_fives_held[actor][RED_FIVE_MAN]:
            tensor[:, :, 23] = 1.0
        if self.red_fives_held[actor][RED_FIVE_PIN]:
            tensor[:, :, 24] = 1.0
        if self.red_fives_held[actor][RED_FIVE_SOU]:
            tensor[:, :, 25] = 1.0

        # Channels 26-31: Belief tracking (NEW)
        self.belief_tracker.update_features(self.hands[actor], actor)
        belief_features = self.belief_tracker.get_features()  # (34, 6)
        for channel_offset in range(6):
            tensor[:, :, 26 + channel_offset] = belief_features[:, channel_offset:channel_offset + 1]

        return tensor

    def build_action_mask(
        self,
        actor: int,
        phase: str,
        shanten_calc: ShantenCalculator,
    ) -> Tuple[np.ndarray, int, bool, bool, bool]:
        mask = np.zeros(NUM_ACTIONS, dtype=np.int8)
        hand = self.hands[actor]
        max_priority = PRIORITY_PASS
        has_ron = has_pon = has_chi = False

        if phase == "discard":
            hand_tile_types = set(hand)
            for tile_id in hand_tile_types:
                mask[tile_id] = 1

            if not self.riichi[actor] and self.wall_remaining >= 4:
                is_closed = len(self.melds[actor]) == 0
                if is_closed and len(hand) == 14:
                    for tile_id in hand_tile_types:
                        test_hand = hand.copy()
                        test_hand.remove(tile_id)
                        if shanten_calc.calculate(test_hand) == 0:
                            mask[ACT_RIICHI] = 1
                            break

            if len(hand) == 14 and shanten_calc.calculate(hand) == -1:
                mask[ACT_TSUMO] = 1
                max_priority = max(max_priority, PRIORITY_RON)

            ankan_tiles = shanten_calc.find_legal_ankan(hand)
            if ankan_tiles:
                mask[ACT_ANKAN] = 1

            existing_pon_tiles = [meld[0] for meld in self.melds[actor] if len(meld) == 3]
            if existing_pon_tiles:
                kakan_tiles = shanten_calc.find_legal_kakan(hand, existing_pon_tiles)
                if kakan_tiles:
                    mask[ACT_KAKAN] = 1

        elif phase == "response":
            mask[ACT_PASS] = 1

            last_discard = self.pending_last_discard

            if last_discard >= 0:
                is_furiten = last_discard in self.furiten_tiles[actor]
                if not is_furiten:
                    test_hand = hand + [last_discard]
                    if shanten_calc.calculate(test_hand) == -1:
                        mask[ACT_RON] = 1
                        has_ron = True
                        max_priority = max(max_priority, PRIORITY_RON)

                prev_player = (self.pending_last_discard_actor - 1) % 4
                if actor == prev_player and last_discard < NUM_SUIT_TILES:
                    chi_combos = shanten_calc.find_legal_chi(hand, last_discard)
                    if chi_combos:
                        mask[ACT_CHI] = 1
                        has_chi = True
                        max_priority = max(max_priority, PRIORITY_CHI)

                if shanten_calc.find_legal_pon(hand, last_discard):
                    mask[ACT_PON] = 1
                    has_pon = True
                    max_priority = max(max_priority, PRIORITY_PON_KAN)

                if shanten_calc.find_legal_daiminkan(hand, last_discard):
                    mask[ACT_DAIMINKAN] = 1
                    has_pon = True
                    max_priority = max(max_priority, PRIORITY_PON_KAN)

        return mask, max_priority, has_ron, has_pon, has_chi


# ==========================================
# MJAI Log Parser
# ==========================================
class MJAILogParser:
    def __init__(self):
        self.state = GameState()
        self.shanten_calc = ShantenCalculator()
        self.parse_errors = 0
        self.events_processed = 0
        self.samples_yielded = 0
        self.response_samples_generated = 0

    def reset(self) -> None:
        self.state.reset()

    def process_event(self, event: Dict[str, Any]) -> List[Tuple[np.ndarray, np.ndarray, int]]:
        self.events_processed += 1
        samples = []

        try:
            event_type = event.get("type")
            if event_type is None:
                logger.warning(f"Event missing 'type' field: {event}")
                self.parse_errors += 1
                return samples

            if event_type == "tsumo":
                samples.extend(self._flush_pending_responses_as_passes())

            if self.state.pending_actor >= 0:
                resolved = self._check_pending_discard_resolution(event)
                if resolved is not None:
                    samples.append(resolved)

            if event_type in ("chi", "pon", "daiminkan", "ankan", "kakan", "hora"):
                resolved_samples = self._resolve_pending_response(event)
                samples.extend(resolved_samples)

            if event_type == "start_kyoku":
                self._handle_start_kyoku(event)
            elif event_type == "tsumo":
                self._handle_tsumo(event)
            elif event_type == "dahai":
                self._handle_dahai(event)
            elif event_type in ("chi", "pon", "daiminkan", "ankan", "kakan"):
                self._handle_meld(event)
            elif event_type == "reach":
                self._handle_reach(event)
            elif event_type == "reach_accepted":
                self._handle_reach_accepted(event)
            elif event_type == "dora":
                self._handle_dora(event)
            elif event_type in ("hora", "ryukyoku"):
                self._handle_round_end(event)
            elif event_type == "end_kyoku":
                self.reset()
            elif event_type == "end_game":
                self.reset()

        except Exception as e:
            logger.error(f"Error processing event: {event}\n{e}")
            import traceback
            traceback.print_exc()
            self.parse_errors += 1

        self.samples_yielded += len(samples)
        return samples

    def _flush_pending_responses_as_passes(self) -> List[Tuple[np.ndarray, np.ndarray, int]]:
        samples = []
        for actor, pending in self.state.pending_responses.items():
            samples.append((pending.state_tensor, pending.action_mask, ACT_PASS))
            self.response_samples_generated += 1
        self.state.pending_responses.clear()
        self.state.response_resolution_order.clear()
        return samples

    def _check_pending_discard_resolution(
        self, event: Dict[str, Any]
    ) -> Optional[Tuple[np.ndarray, np.ndarray, int]]:
        event_type = event.get("type")
        actor = event.get("actor")

        if actor != self.state.pending_actor:
            return None

        action_id = self._event_to_action(event)

        state_tensor = self.state.build_state_tensor(
            self.state.pending_actor,
            is_response_phase=False,
        )
        action_mask, _, _, _, _ = self.state.build_action_mask(
            self.state.pending_actor,
            self.state.pending_phase,
            self.shanten_calc,
        )

        if event_type == "dahai":
            discarded_tile = tile_to_id(event["pai"])
            self.state.furiten_tiles[actor].add(discarded_tile)
            tile_str = event.get("pai")
            if tile_str and is_red_five(tile_str):
                red_idx = red_five_index(tile_str)
                self.state.red_fives_held[actor][red_idx] = False

        self.state.pending_actor = -1
        self.state.pending_phase = ""

        return (state_tensor, action_mask, action_id)

    def _resolve_pending_response(
        self, event: Dict[str, Any]
    ) -> List[Tuple[np.ndarray, np.ndarray, int]]:
        samples = []
        event_type = event.get("type")
        actor = event.get("actor")

        if actor in self.state.pending_responses:
            pending = self.state.pending_responses[actor]
            action_id = self._event_to_action(event)
            samples.append((pending.state_tensor, pending.action_mask, action_id))
            self.response_samples_generated += 1
            del self.state.pending_responses[actor]

        for other_actor, pending in list(self.state.pending_responses.items()):
            samples.append((pending.state_tensor, pending.action_mask, ACT_PASS))
            self.response_samples_generated += 1

        self.state.pending_responses.clear()
        self.state.response_resolution_order.clear()

        return samples

    def _event_to_action(self, event: Dict[str, Any]) -> int:
        event_type = event.get("type")

        if event_type == "dahai":
            return tile_to_id(event["pai"])
        elif event_type == "reach":
            return ACT_RIICHI
        elif event_type == "tsumo":
            actor = event["actor"]
            hand = self.state.hands[actor]
            if len(hand) == 14 and self.shanten_calc.calculate(hand) == -1:
                return ACT_TSUMO
            return ACT_PASS
        elif event_type == "hora":
            if "target" in event:
                return ACT_RON
            return ACT_TSUMO
        elif event_type == "chi":
            return ACT_CHI
        elif event_type == "pon":
            return ACT_PON
        elif event_type == "daiminkan":
            return ACT_DAIMINKAN
        elif event_type == "ankan":
            return ACT_ANKAN
        elif event_type == "kakan":
            return ACT_KAKAN
        return ACT_PASS

    def _handle_start_kyoku(self, event: Dict[str, Any]) -> None:
        self.reset()
        self.state.oya = event.get("oya", 0)
        self.state.honba = event.get("honba", 0)
        self.state.kyotaku = event.get("kyotaku", 0)

        bakaze_str = event.get("bakaze", "E")
        self.state.bakaze = tile_to_id(bakaze_str)

        tehais = event.get("tehais", [])
        for player_idx, hand_tiles in enumerate(tehais):
            for tile_str in hand_tiles:
                tile_id = tile_to_id(tile_str)
                self.state.hands[player_idx].append(tile_id)
                if is_red_five(tile_str):
                    red_idx = red_five_index(tile_str)
                    self.state.red_fives_held[player_idx][red_idx] = True

        dora_marker = event.get("dora_marker")
        if dora_marker:
            dora_id = tile_to_id(dora_marker)
            self.state.dora_indicators.append(dora_id)
            # Record dora in belief tracker
            self.state.belief_tracker.visible_counts[dora_id] += 1

        self.state.wall_remaining = 70

    def _handle_tsumo(self, event: Dict[str, Any]) -> None:
        actor = event["actor"]
        tile_str = event["pai"]
        tile = tile_to_id(tile_str)

        self.state.add_tile_to_hand(actor, tile, tile_str)
        self.state.wall_remaining -= 1

        self.state.pending_actor = actor
        self.state.pending_phase = "discard"

    def _handle_dahai(self, event: Dict[str, Any]) -> None:
        actor = event["actor"]
        tile_str = event["pai"]
        tile = tile_to_id(tile_str)

        self.state.remove_tile_from_hand(actor, tile, tile_str)
        self.state.rivers[actor].append(tile)

        # Update belief tracker
        self.state.belief_tracker.record_discard(actor, tile)

        self.state.pending_last_discard = tile
        self.state.pending_last_discard_actor = actor

        self.state.pending_responses.clear()
        self.state.response_resolution_order.clear()

        responders_by_priority: List[Tuple[int, int]] = []

        for other_actor in range(4):
            if other_actor == actor:
                continue

            mask, priority, has_ron, has_pon, has_chi = self.state.build_action_mask(
                other_actor, "response", self.shanten_calc
            )

            if priority > PRIORITY_PASS:
                state_tensor = self.state.build_state_tensor(
                    other_actor,
                    is_response_phase=True,
                    last_discard=tile,
                    discarder=actor,
                )

                self.state.pending_responses[other_actor] = PendingResponse(
                    actor=other_actor,
                    state_tensor=state_tensor,
                    action_mask=mask,
                    response_priority=priority,
                    has_ron=has_ron,
                    has_pon=has_pon,
                    has_chi=has_chi,
                )

                responders_by_priority.append((priority, other_actor))

        def sort_key(item: Tuple[int, int]) -> Tuple[int, int]:
            priority, seat = item
            distance = (seat - actor) % 4
            return (-priority, distance)

        responders_by_priority.sort(key=sort_key)
        self.state.response_resolution_order = [
            seat for _, seat in responders_by_priority
        ]

    def _handle_meld(self, event: Dict[str, Any]) -> None:
        event_type = event["type"]
        actor = event["actor"]

        if event_type == "chi":
            pai = tile_to_id(event["pai"])
            consumed = [tile_to_id(t) for t in event["consumed"]]
            meld_tiles = sorted([pai] + consumed)
        elif event_type in ("pon", "daiminkan"):
            consumed = [tile_to_id(t) for t in event["consumed"]]
            meld_tiles = sorted(consumed)
        elif event_type == "ankan":
            consumed = [tile_to_id(t) for t in event["consumed"]]
            meld_tiles = sorted(consumed)
        elif event_type == "kakan":
            pai = tile_to_id(event["pai"])
            consumed = [tile_to_id(t) for t in event["consumed"]]
            meld_tiles = sorted([pai] + consumed)
        else:
            meld_tiles = []

        self.state.melds[actor].append(meld_tiles)

        # Update belief tracker
        self.state.belief_tracker.record_meld(actor, meld_tiles)

        for tile in meld_tiles:
            if tile in self.state.hands[actor]:
                self.state.hands[actor].remove(tile)
                break

    def _handle_reach(self, event: Dict[str, Any]) -> None:
        actor = event["actor"]
        self.state.riichi[actor] = True
        # Update belief tracker
        self.state.belief_tracker.record_riichi(actor)

    def _handle_reach_accepted(self, event: Dict[str, Any]) -> None:
        self.state.kyotaku += 1

    def _handle_dora(self, event: Dict[str, Any]) -> None:
        dora_marker = event.get("dora_marker")
        if dora_marker:
            dora_id = tile_to_id(dora_marker)
            self.state.dora_indicators.append(dora_id)
            self.state.belief_tracker.visible_counts[dora_id] += 1

    def _handle_round_end(self, event: Dict[str, Any]) -> None:
        self._flush_pending_responses_as_passes()
        self.state.pending_actor = -1
        self.state.pending_phase = ""


# ==========================================
# Dataset Builder
# ==========================================
def parse_file(
    input_path: Path,
    output_states: List[np.ndarray],
    output_actions: List[int],
    output_masks: List[np.ndarray],
    rank_filter: Optional[RankFilter] = None,
) -> int:
    if rank_filter is not None:
        metadata = rank_filter.extract_metadata(input_path)
        if not rank_filter.should_include(metadata):
            logger.debug(f"Skipping {input_path.name} (rank filter)")
            return 0

    parser = MJAILogParser()
    samples_count = 0

    with open(input_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue

            try:
                event = json.loads(line)
            except json.JSONDecodeError as e:
                logger.warning(f"{input_path}:{line_num} JSON parse error: {e}")
                parser.parse_errors += 1
                continue

            samples = parser.process_event(event)

            for state_tensor, action_mask, action_id in samples:
                output_states.append(state_tensor)
                output_actions.append(action_id)
                output_masks.append(action_mask)
                samples_count += 1

    if parser.parse_errors > 0:
        logger.warning(f"{input_path}: {parser.parse_errors} parse errors")

    logger.info(f"  Parser stats: {parser.response_samples_generated} response samples")
    return samples_count


def build_dataset(
    input_paths: List[Path],
    output_dir: Path,
    chunk_size: int = 100_000,
    rank_filter: Optional[RankFilter] = None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    all_states = []
    all_actions = []
    all_masks = []

    total_samples = 0
    total_files = len(input_paths)

    logger.info(f"Processing {total_files} files...")

    iterator = tqdm(input_paths, desc="Parsing files") if tqdm else input_paths

    for file_idx, input_path in enumerate(iterator, 1):
        samples_count = parse_file(
            input_path, all_states, all_actions, all_masks,
            rank_filter=rank_filter,
        )
        total_samples += samples_count

        if file_idx % 10 == 0 or file_idx == total_files:
            logger.info(f"File {file_idx}/{total_files}: "
                        f"{samples_count} samples (total: {total_samples})")

        if len(all_states) >= chunk_size:
            _save_chunk(all_states, all_actions, all_masks, output_dir, file_idx)
            all_states.clear()
            all_actions.clear()
            all_masks.clear()

    if all_states:
        _save_chunk(all_states, all_actions, all_masks, output_dir, "final")

    logger.info(f"Dataset building complete. Total samples: {total_samples}")

    if rank_filter is not None:
        rank_filter.print_stats()

    _print_statistics(output_dir)


def _save_chunk(states: List[np.ndarray], actions: List[int],
                masks: List[np.ndarray], output_dir: Path, chunk_id: Any) -> None:
    states_array = np.array(states, dtype=np.float32)
    actions_array = np.array(actions, dtype=np.int64)
    masks_array = np.array(masks, dtype=np.int8)

    np.save(output_dir / f"states_chunk_{chunk_id}.npy", states_array)
    np.save(output_dir / f"actions_chunk_{chunk_id}.npy", actions_array)
    np.save(output_dir / f"masks_chunk_{chunk_id}.npy", masks_array)

    logger.info(f"Saved chunk {chunk_id}: {len(states)} samples")


def _print_statistics(output_dir: Path) -> None:
    state_files = sorted(output_dir.glob("states_chunk_*.npy"))

    total_samples = 0
    action_counts = Counter()

    for state_file in state_files:
        chunk_id = state_file.stem.split("_")[-1]
        actions_file = output_dir / f"actions_chunk_{chunk_id}.npy"

        actions = np.load(actions_file)
        total_samples += len(actions)
        action_counts.update(actions.tolist())

    logger.info(f"\n{'='*60}")
    logger.info(f"Dataset Statistics")
    logger.info(f"{'='*60}")
    logger.info(f"Total samples: {total_samples:,}")
    logger.info(f"\nAction distribution (top 15):")

    for action_id, count in action_counts.most_common(15):
        pct = count / total_samples * 100
        action_names = {
            34: "pass", 35: "riichi", 36: "tsumo", 37: "ron",
            38: "chi", 39: "pon", 40: "daiminkan", 41: "ankan", 42: "kakan"
        }
        name = action_names.get(action_id, f"discard_{action_id}")
        logger.info(f"  Action {action_id:2d} ({name:12s}): {count:8,} ({pct:5.2f}%)")

    logger.info(f"{'='*60}")


# ==========================================
# CLI Interface
# ==========================================
def main():
    parser = argparse.ArgumentParser(
        description="Parse MJAI JSONL logs (v6 - belief tracking)"
    )

    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--output", type=str, default="./data/processed")
    parser.add_argument("--chunk_size", type=int, default=100_000)

    rank_group = parser.add_argument_group("Rank Filtering")
    rank_group.add_argument("--min-rank", type=str, default="7dan")
    rank_group.add_argument("--missing-rank-policy", type=str, default="include",
                            choices=["include", "exclude"])
    rank_group.add_argument("--no-require-all-players", action="store_true")
    rank_group.add_argument("--rank-metadata", type=str, default=None)
    rank_group.add_argument("--no-filename-ranks", action="store_true")
    rank_group.add_argument("--no-log-ranks", action="store_true")
    rank_group.add_argument("--no-rank-filter", action="store_true")

    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output)

    if input_path.is_file():
        input_files = [input_path]
    elif input_path.is_dir():
        input_files = sorted(input_path.glob("*.jsonl"))
        if not input_files:
            logger.error(f"No .jsonl files found in {input_path}")
            sys.exit(1)
    else:
        logger.error(f"Input path does not exist: {input_path}")
        sys.exit(1)

    logger.info(f"Found {len(input_files)} input files")

    rank_filter = None
    if not args.no_rank_filter:
        try:
            min_rank = int(args.min_rank)
        except ValueError:
            try:
                min_rank = string_to_rank(args.min_rank)
            except ValueError:
                logger.error(f"Invalid rank: {args.min_rank}")
                sys.exit(1)

        require_all = not args.no_require_all_players

        rank_config = RankConfig(
            min_rank=min_rank,
            missing_rank_policy=args.missing_rank_policy,
            require_all_players=require_all,
            metadata_path=Path(args.rank_metadata) if args.rank_metadata else None,
            use_filename_ranks=not args.no_filename_ranks,
            use_log_ranks=not args.no_log_ranks,
        )

        rank_filter = RankFilter(rank_config)
        logger.info(f"Rank filter enabled: minimum rank = {args.min_rank} ({min_rank})")

    build_dataset(input_files, output_dir, args.chunk_size, rank_filter=rank_filter)


if __name__ == "__main__":
    main()