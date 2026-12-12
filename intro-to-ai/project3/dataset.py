"""Generate matched baseline and our-bot episodes and store the frames.

Ships are the Project 2 generator at one size. Placement 0 on ship i uses the
same seed sequence as a Project 2 trial with that seed, so the layouts are
the usual ones. Further placements are extra draws on the same layout.
Detection noise is not shared between the bots: each policy gets its own
detector stream. The ship and the two endpoints are what is matched.

move_cost must stay positive. At zero our Type B rule is the baseline, and
the comparison the project asks for would be empty.
"""

from __future__ import annotations

import random
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from fire_ship.core import Ship, generate_ship
from lost_bot.search import ShipMap
from project3.record import record_baseline_b, record_expected_b

BOT_BASELINE = 0
BOT_OURS = 1


def _mix(seed: int, ship: int, placement: int, bot: int, stream: int) -> int:
    return (
        seed * 1_000_003
        + ship * 97_031
        + placement * 1_009
        + bot * 9_176
        + stream * 13
    )


def _limit_threads() -> None:
    import os

    os.environ["OMP_NUM_THREADS"] = "1"


def _run_ship(payload: tuple) -> tuple:
    _limit_threads()
    ship_index, dimension, seed, alpha, move_cost, placements = payload
    rng = random.Random(seed + ship_index)
    ship = generate_ship(dimension, rng)
    ship_map = ShipMap(ship)
    pairs = [rng.sample(range(len(ship_map.cells)), 2)]
    for placement in range(1, placements):
        extra = random.Random(seed + 100_000 * placement + ship_index)
        pairs.append(extra.sample(range(len(ship_map.cells)), 2))

    episodes = []
    for placement, (start, lost) in enumerate(pairs):
        for bot in (BOT_BASELINE, BOT_OURS):
            detect_rng = random.Random(_mix(seed, ship_index, placement, bot, 1))
            policy_rng = random.Random(_mix(seed, ship_index, placement, bot, 2))
            if bot == BOT_BASELINE:
                recorded = record_baseline_b(
                    ship_map, start, lost, alpha, move_cost, policy_rng, detect_rng
                )
            else:
                recorded = record_expected_b(
                    ship_map, start, lost, alpha, move_cost, detect_rng, policy_rng
                )
            episodes.append(
                {
                    "placement": placement,
                    "bot": bot,
                    "start": start,
                    "lost": lost,
                    "moves": recorded.moves,
                    "detects": recorded.detects,
                    "found": recorded.found,
                    "positions": recorded.positions,
                    "origins": recorded.origins,
                    "targets": recorded.targets,
                    "walked": recorded.walked,
                    "moves_so_far": recorded.moves_so_far,
                    "remaining": recorded.remaining,
                    "beliefs": recorded.beliefs,
                }
            )
    cells = np.array(ship_map.cells, dtype=np.int16)
    return ship_index, cells, episodes


def generate(
    ships: int,
    placements: int,
    dimension: int = 40,
    seed: int = 440,
    alpha: float = 0.2,
    move_cost: float = 1.0,
    workers: int = 1,
) -> dict:
    """Run both bots on every ship and placement. Returns the in-memory dataset."""
    if ships < 3:
        raise ValueError("need at least three ships so train, validation, and test all exist")
    if placements < 1:
        raise ValueError("need at least one placement")
    if move_cost <= 0.0:
        raise ValueError("move_cost must be positive, or our bot is the baseline")
    if alpha <= 0.0:
        raise ValueError("alpha must be positive")
    payloads = [
        (ship, dimension, seed, alpha, move_cost, placements) for ship in range(ships)
    ]
    if workers <= 1:
        results = []
        for index, payload in enumerate(payloads, start=1):
            results.append(_run_ship(payload))
            print(f"generated {index}/{ships}", flush=True)
    else:
        results = []
        with ProcessPoolExecutor(max_workers=workers, initializer=_limit_threads) as pool:
            futures = [pool.submit(_run_ship, payload) for payload in payloads]
            for index, future in enumerate(as_completed(futures), start=1):
                results.append(future.result())
                print(f"generated {index}/{ships}", flush=True)
    results.sort(key=lambda item: item[0])
    return _assemble(results, dimension, seed, alpha, move_cost, placements)


def _assemble(results, dimension, seed, alpha, move_cost, placements) -> dict:
    cell_rows = []
    cell_cols = []
    ship_offsets = [0]
    frame_ship = []
    frame_placement = []
    frame_bot = []
    frame_episode = []
    frame_pos = []
    frame_origin = []
    frame_target = []
    frame_walked = []
    frame_moves = []
    frame_remaining = []
    belief_parts = []
    belief_offsets = [0]
    episode_ship = []
    episode_placement = []
    episode_bot = []
    episode_moves = []
    episode_detects = []
    episode_found = []
    episode_start = []
    episode_lost = []

    episode_id = 0
    for ship_index, cells, episodes in results:
        cell_rows.append(cells[:, 0])
        cell_cols.append(cells[:, 1])
        ship_offsets.append(ship_offsets[-1] + len(cells))
        for episode in episodes:
            count = int(episode["detects"])
            if count != len(episode["positions"]):
                raise RuntimeError("detection count does not match recorded frames")
            if episode["bot"] == BOT_OURS and not np.array_equal(
                episode["positions"], episode["targets"]
            ):
                raise RuntimeError("our bot must sense at the cell it walked to")
            if episode["found"]:
                remaining = episode["remaining"]
                if int(remaining[-1]) != 0 or int(remaining.min()) < 0:
                    raise RuntimeError("finished episode has a bad remaining-step label")
                if int(episode["moves_so_far"][-1]) != int(episode["moves"]):
                    raise RuntimeError("last frame does not sit at the end of a finished search")
            belief = np.asarray(episode["beliefs"], dtype=np.float32)
            if belief.shape != (count, len(cells)):
                raise RuntimeError("belief width does not match the ship")
            sums = belief.sum(axis=1)
            if np.any(sums <= 0):
                raise RuntimeError("a frame was stored with an empty belief")
            frame_ship.extend([ship_index] * count)
            frame_placement.extend([episode["placement"]] * count)
            frame_bot.extend([episode["bot"]] * count)
            frame_episode.extend([episode_id] * count)
            frame_pos.extend(episode["positions"].tolist())
            frame_origin.extend(episode["origins"].tolist())
            frame_target.extend(episode["targets"].tolist())
            frame_walked.extend(episode["walked"].tolist())
            frame_moves.extend(episode["moves_so_far"].tolist())
            frame_remaining.extend(episode["remaining"].tolist())
            for row in range(count):
                belief_parts.append(np.asarray(belief[row], dtype=np.float32))
                belief_offsets.append(belief_offsets[-1] + int(belief.shape[1]))
            episode_ship.append(ship_index)
            episode_placement.append(episode["placement"])
            episode_bot.append(episode["bot"])
            episode_moves.append(episode["moves"])
            episode_detects.append(count)
            episode_found.append(bool(episode["found"]))
            episode_start.append(episode["start"])
            episode_lost.append(episode["lost"])
            episode_id += 1

    if len(belief_offsets) != len(frame_pos) + 1:
        raise RuntimeError("each frame needs its own belief")
    return {
        "dimension": dimension,
        "seed": seed,
        "alpha": alpha,
        "move_cost": move_cost,
        "placements": placements,
        "n_ships": len(results),
        "ship_cell_rows": np.concatenate(cell_rows).astype(np.int16),
        "ship_cell_cols": np.concatenate(cell_cols).astype(np.int16),
        "ship_offsets": np.asarray(ship_offsets, dtype=np.int64),
        "frame_ship": np.asarray(frame_ship, dtype=np.int16),
        "frame_placement": np.asarray(frame_placement, dtype=np.int16),
        "frame_bot": np.asarray(frame_bot, dtype=np.int8),
        "frame_episode": np.asarray(frame_episode, dtype=np.int32),
        "frame_pos": np.asarray(frame_pos, dtype=np.int32),
        "frame_origin": np.asarray(frame_origin, dtype=np.int32),
        "frame_target": np.asarray(frame_target, dtype=np.int32),
        "frame_walked": np.asarray(frame_walked, dtype=np.int32),
        "frame_moves": np.asarray(frame_moves, dtype=np.int32),
        "frame_remaining": np.asarray(frame_remaining, dtype=np.int32),
        "belief_flat": np.concatenate(belief_parts).astype(np.float32),
        "belief_offsets": np.asarray(belief_offsets, dtype=np.int64),
        "episode_ship": np.asarray(episode_ship, dtype=np.int16),
        "episode_placement": np.asarray(episode_placement, dtype=np.int16),
        "episode_bot": np.asarray(episode_bot, dtype=np.int8),
        "episode_moves": np.asarray(episode_moves, dtype=np.int32),
        "episode_detects": np.asarray(episode_detects, dtype=np.int32),
        "episode_found": np.asarray(episode_found, dtype=np.bool_),
        "episode_start": np.asarray(episode_start, dtype=np.int32),
        "episode_lost": np.asarray(episode_lost, dtype=np.int32),
    }


def save_dataset(dataset: dict, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    arrays = {key: np.asarray(value) for key, value in dataset.items()}
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    temporary.replace(path)


def load_dataset(path: Path) -> dict:
    with np.load(path) as stored:
        dataset = {key: stored[key] for key in stored.files}
    for key in ("dimension", "seed", "placements", "n_ships"):
        dataset[key] = int(dataset[key])
    dataset["alpha"] = float(dataset["alpha"])
    dataset["move_cost"] = float(dataset["move_cost"])
    return dataset


def ship_cells(dataset: dict, ship: int) -> np.ndarray:
    start = int(dataset["ship_offsets"][ship])
    end = int(dataset["ship_offsets"][ship + 1])
    rows = dataset["ship_cell_rows"][start:end]
    cols = dataset["ship_cell_cols"][start:end]
    return np.column_stack([rows, cols])


def frame_belief(dataset: dict, frame: int) -> np.ndarray:
    start = int(dataset["belief_offsets"][frame])
    end = int(dataset["belief_offsets"][frame + 1])
    return dataset["belief_flat"][start:end].astype(np.float64, copy=False)


def rebuild_map(dataset: dict, ship: int) -> ShipMap:
    cells = ship_cells(dataset, ship)
    open_cells = frozenset((int(row), int(col)) for row, col in cells)
    return ShipMap(Ship(int(dataset["dimension"]), open_cells, 0, 0))
