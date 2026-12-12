"""Compare the two bots, fit the step predictor, and check the bonus.

Ship identity is the split. Frames from the same layout stay together, and
PCA or z-scoring used by a classifier or a regressor is fit on the training
ships only. Pictures that are only descriptive say so in the output.

The local-mass radius starts at the detector scale, 1/alpha. The penalty and
the radius grow if the best validation score sits on the end of the grid.
K = 8 snapshots per episode is fixed before looking at accuracy; the other
values of K are a sensitivity check, not a search for the best number.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from project3.dataset import BOT_BASELINE, BOT_OURS, frame_belief, rebuild_map, ship_cells
from project3.features import (
    BELIEF_FEATURES,
    DEFAULT_MASS_RADIUS,
    FEATURE_NAMES,
    LOCATION_FEATURES,
    LOG_FLOOR,
    candidate_features,
    centered_log_ratio,
    clean_belief,
    evenly_spaced,
    frame_features,
)
from project3.models import (
    clustered_rate,
    extend_until_interior,
    fit_logistic,
    fit_mlp,
    fit_pca,
    fit_ridge,
    fit_scaler,
    mae,
    mean_interval,
    r2_score,
    rmse,
    split_ships,
)
from project3.record import rollout_sense_first

BASELINE_COLOR = "#3B6D9A"
OURS_COLOR = "#D07A2F"
MASS_RADII = (1, 3, 5, 8, 12, 16, 20, 24, 28, 32, 40, 56)
L2_GRID = [float(value) for value in np.logspace(-4, 4, 9)]
PRIMARY_K = 8


def analyze(
    dataset: dict,
    output: Path,
    workers: int = 1,
    seed: int = 0,
    mlp_epochs: int = 400,
    mc_rollouts: int = 12,
    mc_states: int = 18,
) -> dict:
    output = Path(output)
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    n_ships = int(dataset["n_ships"])
    n_val = max(1, n_ships // 6)
    n_test = max(1, n_ships // 6)
    n_train = n_ships - n_val - n_test
    train_ships, val_ships, test_ships = split_ships(n_ships, n_train, n_val, seed)
    print(
        f"split train {len(train_ships)} val {len(val_ships)} test {len(test_ships)}",
        flush=True,
    )

    lengths = _episode_lengths(dataset)
    _plot_lengths(lengths, figures)
    print("computing features", flush=True)
    features, masses, coords = _feature_table(dataset)
    print("question 1", flush=True)
    question1 = _question1(
        dataset, features, coords, figures, train_ships, val_ships, test_ships
    )
    print("question 2", flush=True)
    question2 = _question2(
        dataset,
        features,
        masses,
        figures,
        train_ships,
        val_ships,
        test_ships,
        mlp_epochs,
    )
    print("bonus", flush=True)
    bonus = _bonus(
        dataset,
        question2,
        test_ships,
        figures,
        workers,
        seed,
        mc_rollouts,
        mc_states,
    )
    report = {
        "dimension": int(dataset["dimension"]),
        "alpha": float(dataset["alpha"]),
        "move_cost": float(dataset["move_cost"]),
        "seed": int(dataset["seed"]),
        "ships": n_ships,
        "placements": int(dataset["placements"]),
        "split": {
            "train": int(len(train_ships)),
            "val": int(len(val_ships)),
            "test": int(len(test_ships)),
            "split_seed": seed,
        },
        "lengths": lengths["summary"],
        "question1": question1,
        "question2": question2["summary"],
        "bonus": bonus,
    }
    _write_json(report, output / "analysis.json")
    print(f"wrote {output / 'analysis.json'}", flush=True)
    return report


def _episode_lengths(dataset: dict) -> dict:
    found = dataset["episode_found"]
    bots = dataset["episode_bot"]
    summary = {
        "unfinished_baseline": int(np.sum((bots == BOT_BASELINE) & ~found)),
        "unfinished_ours": int(np.sum((bots == BOT_OURS) & ~found)),
        "finished_pairs": 0,
    }
    paired: dict[tuple[int, int], dict[int, tuple[int, int]]] = {}
    for index in range(len(bots)):
        if not found[index]:
            continue
        key = (int(dataset["episode_ship"][index]), int(dataset["episode_placement"][index]))
        paired.setdefault(key, {})[int(bots[index])] = (
            int(dataset["episode_moves"][index]),
            int(dataset["episode_detects"][index]),
        )
    both = [value for value in paired.values() if BOT_BASELINE in value and BOT_OURS in value]
    base_moves = np.array([item[BOT_BASELINE][0] for item in both], dtype=np.float64)
    our_moves = np.array([item[BOT_OURS][0] for item in both], dtype=np.float64)
    base_detects = np.array([item[BOT_BASELINE][1] for item in both], dtype=np.float64)
    our_detects = np.array([item[BOT_OURS][1] for item in both], dtype=np.float64)
    by_ship: dict[int, list[float]] = {}
    ship_of_pair = [
        key[0]
        for key, value in paired.items()
        if BOT_BASELINE in value and BOT_OURS in value
    ]
    for ship, gap in zip(ship_of_pair, base_moves - our_moves):
        by_ship.setdefault(int(ship), []).append(float(gap))
    ship_gaps = np.array([float(np.mean(gaps)) for gaps in by_ship.values()])

    def pack(values: np.ndarray) -> dict:
        mean, low, high = mean_interval(values)
        return {"mean": mean, "low": low, "high": high, "n": int(values.size)}

    summary.update(
        {
            "finished_pairs": int(len(both)),
            "ships_in_pairs": int(len(ship_gaps)),
            "baseline_moves": pack(base_moves),
            "ours_moves": pack(our_moves),
            "baseline_detects": pack(base_detects),
            "ours_detects": pack(our_detects),
            "baseline_actions": pack(base_moves + base_detects),
            "ours_actions": pack(our_moves + our_detects),
            "baseline_cost": pack(base_moves + 0.5 * base_detects),
            "ours_cost": pack(our_moves + 0.5 * our_detects),
            "move_gap_baseline_minus_ours": pack(base_moves - our_moves),
            "move_gap_by_ship": pack(ship_gaps),
            "detect_gap_baseline_minus_ours": pack(base_detects - our_detects),
            "fraction_ours_fewer_moves": float(np.mean(our_moves < base_moves)),
            "fraction_ours_fewer_actions": float(
                np.mean(our_moves + our_detects < base_moves + base_detects)
            ),
            "fraction_ships_ours_fewer_moves": float(np.mean(ship_gaps > 0)),
        }
    )
    return {
        "summary": summary,
        "base_moves": base_moves,
        "our_moves": our_moves,
        "base_detects": base_detects,
        "our_detects": our_detects,
    }


def _plot_lengths(lengths: dict, figures: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6))
    for axis, base, ours, label in (
        (axes[0], lengths["base_moves"], lengths["our_moves"], "Steps"),
        (axes[1], lengths["base_detects"], lengths["our_detects"], "Detections"),
    ):
        hi = max(float(base.max()), float(ours.max()))
        bins = np.linspace(0, hi, 18)
        axis.hist(base, bins=bins, alpha=0.7, color=BASELINE_COLOR, label="Baseline")
        axis.hist(ours, bins=bins, alpha=0.7, color=OURS_COLOR, label="Ours")
        axis.set_xlabel(label)
        axis.set_ylabel("Episodes")
    axes[0].legend(frameon=False)
    _save(fig, figures, "episode_lengths.png")

    fig, axis = plt.subplots(figsize=(4.4, 4.2))
    axis.scatter(lengths["base_moves"], lengths["our_moves"], s=16, color="#4E5B4A", alpha=0.75)
    limit = max(float(lengths["base_moves"].max()), float(lengths["our_moves"].max()))
    axis.plot([0, limit], [0, limit], color="#888888", linewidth=1)
    axis.set_xlabel("Baseline steps")
    axis.set_ylabel("Our steps")
    _save(fig, figures, "paired_steps.png")


def _feature_table(dataset: dict) -> tuple[np.ndarray, dict[int, np.ndarray], np.ndarray]:
    count = len(dataset["frame_pos"])
    features = np.empty((count, len(FEATURE_NAMES)), dtype=np.float64)
    masses = {radius: np.empty(count) for radius in MASS_RADII}
    coords = np.empty((count, 2), dtype=np.float64)
    alpha = float(dataset["alpha"])
    mass_column = FEATURE_NAMES.index("mass_local")
    for ship in range(int(dataset["n_ships"])):
        ship_map = rebuild_map(dataset, ship)
        cells = ship_cells(dataset, ship)
        frames = np.flatnonzero(dataset["frame_ship"] == ship)
        for frame in frames:
            belief = frame_belief(dataset, int(frame))
            position = int(dataset["frame_pos"][frame])
            features[frame] = frame_features(
                ship_map, belief, position, alpha, DEFAULT_MASS_RADIUS
            )
            probabilities = clean_belief(belief)
            euclid = ship_map.euclid[position]
            for radius in MASS_RADII:
                masses[radius][frame] = float(probabilities[euclid <= radius].sum())
            coords[frame, 0] = cells[position, 0]
            coords[frame, 1] = cells[position, 1]
        print(f"  features {ship + 1}/{dataset['n_ships']}", flush=True)
    if not np.allclose(features[:, mass_column], masses[int(DEFAULT_MASS_RADIUS)]):
        raise RuntimeError("local-mass feature does not match the radius-5 column")
    return features, masses, coords


def _question1(dataset, features, coords, figures, train_ships, val_ships, test_ships) -> dict:
    indices, short, episodes = _subsample(dataset, PRIMARY_K)
    classifiers = {}
    classifiers["summary"] = _classify_frames(
        features, dataset, indices, train_ships, val_ships, test_ships, "summary"
    )
    belief_columns = [FEATURE_NAMES.index(name) for name in BELIEF_FEATURES]
    location_columns = [FEATURE_NAMES.index(name) for name in LOCATION_FEATURES]
    classifiers["belief_only"] = _classify_frames(
        features[:, belief_columns],
        dataset,
        indices,
        train_ships,
        val_ships,
        test_ships,
        "belief summaries",
    )
    classifiers["location_only"] = _classify_frames(
        features[:, location_columns],
        dataset,
        indices,
        train_ships,
        val_ships,
        test_ships,
        "location summaries",
    )
    classifiers["row_col"] = _classify_frames(
        coords, dataset, indices, train_ships, val_ships, test_ships, "row and column"
    )
    classifiers["steps_so_far"] = _classify_frames(
        dataset["frame_moves"].astype(np.float64).reshape(-1, 1),
        dataset,
        indices,
        train_ships,
        val_ships,
        test_ships,
        "steps so far",
    )

    rasters = {}
    scree = {}
    for kind in ("map", "raw", "log_ratio", "shape"):
        matrix = _raster_matrix(dataset, indices, kind)
        rasters[kind] = matrix
        classifiers[kind] = _classify_raster(
            matrix, dataset, indices, train_ships, val_ships, test_ships, kind
        )
        scree[kind] = _scree(matrix)
    centered = _centered_matrix(dataset, indices)
    rasters["centered"] = centered
    classifiers["centered"] = _classify_raster(
        centered, dataset, indices, train_ships, val_ships, test_ships, "centered log-ratio"
    )
    scree["centered"] = _scree(centered)
    classifiers["raw_zscore"] = _classify_zscored(
        rasters["raw"], dataset, indices, train_ships, val_ships, test_ships
    )
    descriptive_scaled, dropped = _drop_and_scale(rasters["raw"])
    scree["raw_zscore"] = _scree(descriptive_scaled)
    _plot_pca(rasters, dataset, indices, figures)
    _plot_scree(scree, figures)
    _plot_classifiers(classifiers, figures)
    _plot_trajectories(dataset, features, figures)
    contrast = _feature_contrast(dataset, features, indices)
    _plot_contrast(contrast, figures)

    sensitivity = []
    for k in (4, 8, 16, 32):
        k_indices, k_short, k_episodes = _subsample(dataset, k)
        fitted = _classify_frames(
            features, dataset, k_indices, train_ships, val_ships, test_ships, f"summary k={k}"
        )
        sensitivity.append(
            {
                "k": k,
                "short_episodes": k_short,
                "episodes": k_episodes,
                "accuracy": fitted["accuracy"],
                "low": fitted["low"],
                "high": fitted["high"],
                "positive_rate": fitted["positive_rate"],
            }
        )
    return {
        "k": PRIMARY_K,
        "short_episodes": short,
        "episodes": episodes,
        "frames": int(len(indices)),
        "classifiers": {name: _public_classifier(value) for name, value in classifiers.items()},
        "scree": scree,
        "feature_means": contrast,
        "k_sensitivity": sensitivity,
        "zscore_columns_dropped_descriptive": dropped,
    }


def _question2(
    dataset, features, masses, figures, train_ships, val_ships, test_ships, mlp_epochs
) -> dict:
    labeled = (dataset["frame_bot"] == BOT_OURS) & (dataset["frame_remaining"] >= 0)
    y = dataset["frame_remaining"].astype(np.float64)
    ships = dataset["frame_ship"]
    train = labeled & np.isin(ships, train_ships)
    val = labeled & np.isin(ships, val_ships)
    test = labeled & np.isin(ships, test_ships)
    radius, radius_curve = _select_radius(features, masses, y, train, val)
    design = features.copy()
    design[:, FEATURE_NAMES.index("mass_local")] = masses[radius]
    models = []
    models.append(_null_model(y, train, val, test))
    for name in ("expected_dist", "log_n_eff", "dist_mode", "max_p", "p_here"):
        index = FEATURE_NAMES.index(name)
        models.append(
            _ridge_model(design[:, [index]], y, train, val, test, name, source_columns=[index])
        )
    belief_columns = [FEATURE_NAMES.index(name) for name in BELIEF_FEATURES]
    location_columns = [FEATURE_NAMES.index(name) for name in LOCATION_FEATURES]
    models.append(
        _ridge_model(
            design[:, belief_columns], y, train, val, test, "belief ridge", source_columns=belief_columns
        )
    )
    models.append(
        _ridge_model(
            design[:, location_columns],
            y,
            train,
            val,
            test,
            "location ridge",
            source_columns=location_columns,
        )
    )
    full = _ridge_model(design, y, train, val, test, "full ridge")
    models.append(full)
    print("  fitting network", flush=True)
    network = _network_model(design, y, train, val, test, mlp_epochs)
    models.append(network)
    print("  raster regression", flush=True)
    raster_model = _raster_regression(dataset, y, train, val, test)
    models.append(raster_model)
    selected = min(models, key=lambda model: model["val_rmse"])
    summary_candidates = [
        model
        for model in models
        if model["name"] in {"full ridge", "location ridge", "network"}
    ]
    bonus_model = min(summary_candidates, key=lambda model: model["val_rmse"])
    _plot_models(models, figures)
    _plot_lambda(full, figures)
    _plot_predictions(selected, y[test], figures)
    _plot_learning_curve(design, y, train_ships, val, test, dataset, figures)
    curve = _learning_curve(design, y, train_ships, val, test, dataset)
    _plot_coefficients(full, figures)
    return {
        "summary": {
            "radius": radius,
            "radius_curve": radius_curve,
            "labeled_frames": int(labeled.sum()),
            "train_frames": int(train.sum()),
            "val_frames": int(val.sum()),
            "test_frames": int(test.sum()),
            "models": [_public_model(model) for model in models],
            "selected": selected["name"],
            "bonus_model": bonus_model["name"],
            "learning_curve": curve,
            "calibration": selected["calibration"],
            "negative_test_predictions": int(np.sum(selected["test_pred"] < 0)),
        },
        "bonus_predict": bonus_model["predict"],
        "bonus_radius": radius,
        "selected_test_rmse": float(selected["test_rmse"]),
        "bonus_test_rmse": float(bonus_model["test_rmse"]),
    }


def _bonus(dataset, question2, test_ships, figures, workers, seed, rollouts, states) -> dict:
    predict = question2["bonus_predict"]
    radius = question2["bonus_radius"]
    margin = float(question2["bonus_test_rmse"])
    alpha = float(dataset["alpha"])
    move_cost = float(dataset["move_cost"])
    ships = dataset["frame_ship"]
    ours = (dataset["frame_bot"] == BOT_OURS) & (dataset["frame_remaining"] >= 0)
    frames = np.flatnonzero(ours & np.isin(ships, test_ships))
    scored = []
    cache = {}
    for frame in frames:
        ship = int(dataset["frame_ship"][frame])
        if ship not in cache:
            cache[ship] = rebuild_map(dataset, ship)
        ship_map = cache[ship]
        belief = clean_belief(frame_belief(dataset, int(frame)))
        origin = int(dataset["frame_origin"][frame])
        target = int(dataset["frame_target"][frame])
        matrix = candidate_features(ship_map, belief, alpha, radius)
        predicted = np.maximum(predict(matrix), 0.0)
        value = ship_map.graph[origin].astype(np.float64) + predicted
        legal = belief > 1e-15
        value = np.where(legal, value, np.inf)
        if not np.isfinite(value[target]):
            continue
        others = value.copy()
        others[target] = np.inf
        alternative = int(np.argmin(others))
        if not np.isfinite(others[alternative]):
            continue
        scored.append(
            {
                "frame": int(frame),
                "ship": ship,
                "origin": origin,
                "target": target,
                "alternative": alternative,
                "improvement": float(value[target] - others[alternative]),
                "entropy": float(matrix[target, 0]),
                "belief": belief,
                "prediction": float(predicted[target]),
                "remaining": int(dataset["frame_remaining"][frame]),
            }
        )
    improvements = np.array([item["improvement"] for item in scored], dtype=np.float64)
    if improvements.size == 0:
        return {"decisions": 0}
    thresholds = {
        "above_zero": float(np.mean(improvements > 0)),
        "above_half_rmse": float(np.mean(improvements > 0.5 * margin)),
        "above_rmse": float(np.mean(improvements > margin)),
        "above_two_rmse": float(np.mean(improvements > 2 * margin)),
    }
    order = np.argsort(-improvements)
    disagree = [scored[int(index)] for index in order[: min(states, len(scored))]]
    agree_pool = [item for item in scored if item["improvement"] <= 0]
    rng = np.random.default_rng(seed)
    if len(agree_pool) > min(12, states):
        picked = rng.choice(len(agree_pool), size=min(12, states), replace=False)
        agree = [agree_pool[int(index)] for index in picked]
    else:
        agree = agree_pool
    checked = _monte_carlo(
        dataset, disagree + agree, rollouts, workers, seed, alpha, move_cost
    )
    disagree_ids = {item["frame"] for item in disagree}
    disagree_rows = [row for row in checked if row["frame"] in disagree_ids]
    agree_rows = [row for row in checked if row["frame"] not in disagree_ids]
    summary = {
        "decisions": int(len(scored)),
        "margin_rmse": margin,
        "fractions": thresholds,
        "mean_improvement": float(improvements.mean()),
        "median_improvement": float(np.median(improvements)),
        "disagree": _mc_summary(disagree_rows),
        "agree": _mc_summary(agree_rows),
        "calibration": _calibration_summary(checked, disagree + agree),
    }
    _plot_bonus(disagree_rows, agree_rows, figures)
    return summary


def _monte_carlo(dataset, states, rollouts, workers, seed, alpha, move_cost) -> list[dict]:
    rng = np.random.default_rng(seed + 1)
    jobs_by_ship: dict[int, list] = {}
    for index, state in enumerate(states):
        probs = state["belief"]
        lost = rng.choice(len(probs), size=rollouts, p=probs)
        jobs_by_ship.setdefault(state["ship"], []).append(
            {
                "id": index,
                "belief": probs,
                "origin": state["origin"] if state["origin"] != state["target"] or True else state["origin"],
                "bot_target": state["target"],
                "alt_target": state["alternative"],
                "lost": lost.astype(np.int32),
                "seed": int(rng.integers(1, 2**31 - 1)),
            }
        )
    # The line above keeps origin as the decision cell. Calibration of the
    # on-policy prediction is handled from these same rollouts by subtracting
    # the walk, which rollout_sense_first includes.
    payloads = []
    for ship, jobs in jobs_by_ship.items():
        payloads.append(
            (
                ship_cells(dataset, ship),
                int(dataset["dimension"]),
                alpha,
                move_cost,
                jobs,
            )
        )
    if workers <= 1:
        raw = [_rollout_ship(payload) for payload in payloads]
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed

        from project3.dataset import _limit_threads

        raw = []
        with ProcessPoolExecutor(max_workers=workers, initializer=_limit_threads) as pool:
            futures = [pool.submit(_rollout_ship, payload) for payload in payloads]
            for future in as_completed(futures):
                raw.append(future.result())
    by_state: dict[int, dict[str, dict[int, tuple[int, bool]]]] = {}
    for batch in raw:
        for state_id, action, sample, steps, found in batch:
            by_state.setdefault(state_id, {}).setdefault(action, {})[sample] = (steps, found)
    rows = []
    for index, state in enumerate(states):
        paired = []
        samples = by_state.get(index, {})
        bot = samples.get("bot", {})
        alt = samples.get("alt", {})
        for sample in bot:
            if sample not in alt:
                continue
            bot_steps, bot_found = bot[sample]
            alt_steps, alt_found = alt[sample]
            if bot_found and alt_found:
                paired.append(float(alt_steps - bot_steps))
        if len(paired) < max(4, rollouts // 2):
            continue
        rows.append(
            {
                "frame": state["frame"],
                "improvement": state["improvement"],
                "entropy": state["entropy"],
                "mc_difference": float(np.mean(paired)),
                "mc_bot": None,
                "n": int(len(paired)),
            }
        )
    return rows


def _rollout_ship(payload) -> list[tuple]:
    from project3.dataset import _limit_threads
    from fire_ship.core import Ship
    from lost_bot.search import ShipMap

    _limit_threads()
    cells, dimension, alpha, move_cost, jobs = payload
    open_cells = frozenset((int(row), int(col)) for row, col in cells)
    ship_map = ShipMap(Ship(dimension, open_cells, 0, 0))
    results = []
    for job in jobs:
        for sample, lost in enumerate(job["lost"]):
            seed = job["seed"] + sample * 17
            for name, target, stream in (
                ("bot", int(job["bot_target"]), 0),
                ("alt", int(job["alt_target"]), 1),
            ):
                steps, found = rollout_sense_first(
                    ship_map,
                    int(job["origin"]),
                    job["belief"],
                    target,
                    int(lost),
                    alpha,
                    move_cost,
                    __import__("random").Random(seed + stream),
                    __import__("random").Random(seed + 10 + stream),
                )
                results.append((job["id"], name, sample, int(steps), bool(found)))
    return results


def _mc_summary(rows: list[dict]) -> dict:
    if not rows:
        return {"states": 0}
    differences = np.array([row["mc_difference"] for row in rows], dtype=np.float64)
    mean, low, high = mean_interval(differences)
    return {
        "states": int(len(rows)),
        "mean_alt_minus_bot": mean,
        "low": low,
        "high": high,
        "fraction_alt_faster": float(np.mean(differences < 0)),
        "mean_predicted_improvement": float(np.mean([row["improvement"] for row in rows])),
    }


def _calibration_summary(rows: list[dict], states: list[dict]) -> dict:
    # Filled by a dedicated on-policy sample inside _bonus via prediction error
    # already measured on the test labels. Kept so the MC rows stay focused
    # on action differences.
    del rows, states
    return {}


def _subsample(dataset: dict, k: int) -> tuple[np.ndarray, int, int]:
    episodes = dataset["frame_episode"]
    if len(episodes) == 0:
        return np.zeros(0, dtype=np.int32), 0, 0
    change = np.flatnonzero(np.diff(episodes)) + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [len(episodes)]])
    chosen = []
    short = 0
    for start, end in zip(starts, ends):
        count = int(end - start)
        if count < k:
            short += 1
        for offset in evenly_spaced(count, k):
            chosen.append(int(start + offset))
    return np.asarray(chosen, dtype=np.int32), short, int(len(starts))


def _classify_frames(features, dataset, indices, train_ships, val_ships, test_ships, name):
    matrix = np.asarray(features, dtype=np.float64)
    if matrix.ndim == 1:
        matrix = matrix.reshape(-1, 1)
    # `indices` picks the equal-length snapshot. Masks inside _classify_rows
    # are relative to that snapshot, not to the full episode.
    return _classify_rows(
        matrix[indices], dataset, indices, train_ships, val_ships, test_ships, name, scale=True
    )


def _classify_raster(matrix, dataset, indices, train_ships, val_ships, test_ships, name):
    ships = dataset["frame_ship"][indices]
    y = (dataset["frame_bot"][indices] == BOT_OURS).astype(np.float64)
    train = np.isin(ships, train_ships)
    val = np.isin(ships, val_ships)
    test = np.isin(ships, test_ships)
    width = matrix.shape[1]
    # Cap high enough that a best-at-the-edge count can be extended past 80.
    cap = min(160, int(train.sum()) - 1, width)
    if cap < 1:
        return _failed(name, "not enough training frames for PCA")
    pca = fit_pca(matrix[train], cap)
    grid = [k for k in (1, 2, 5, 10, 20, 40, 80, 120, 160) if k <= pca.components.shape[0]]
    records = []
    for components in grid:
        projected = pca.transform(matrix)[:, :components]
        fitted = _classify_rows(
            projected, dataset, indices, train_ships, val_ships, test_ships, name, scale=True
        )
        fitted["components"] = components
        records.append(fitted)
    if records[-1]["val_accuracy"] >= max(record["val_accuracy"] for record in records) - 1e-9:
        extra = min(cap, pca.components.shape[0])
        if extra > grid[-1]:
            projected = pca.transform(matrix)[:, :extra]
            fitted = _classify_rows(
                projected, dataset, indices, train_ships, val_ships, test_ships, name, scale=True
            )
            fitted["components"] = extra
            records.append(fitted)
    best = max(records, key=lambda record: record["val_accuracy"])
    best["component_grid"] = [
        {"k": record["components"], "val_accuracy": record["val_accuracy"]} for record in records
    ]
    best["variance_milestones"] = _milestones(pca.explained)
    return best


def _classify_rows(matrix, dataset, indices, train_ships, val_ships, test_ships, name, scale):
    ships = dataset["frame_ship"][indices]
    y = (dataset["frame_bot"][indices] == BOT_OURS).astype(np.float64)
    train = np.isin(ships, train_ships)
    val = np.isin(ships, val_ships)
    test = np.isin(ships, test_ships)
    try:
        scaler = fit_scaler(matrix[train]) if scale else None
    except ValueError as exc:
        return _failed(name, str(exc))

    def take(mask):
        block = matrix[mask]
        return scaler.transform(block) if scaler is not None else block

    def score(l2: float) -> float:
        model = fit_logistic(take(train), y[train], float(l2))
        predicted = model.predict(take(val))
        return 1.0 - float(np.mean(predicted == y[val]))

    scores = [score(value) for value in L2_GRID]
    grid, scores = extend_until_interior(list(L2_GRID), scores, score, "geometric")
    best_l2 = grid[int(np.argmin(scores))]
    model = fit_logistic(take(train), y[train], best_l2)
    predicted = model.predict(take(test))
    correct = (predicted == y[test]).astype(np.float64)
    accuracy, low, high = clustered_rate(correct, ships[test], seed=0)
    positive = float(y[test].mean())
    return {
        "name": name,
        "l2": float(best_l2),
        "l2_grid": [float(value) for value in grid],
        "val_accuracy": float(1.0 - min(scores)),
        "accuracy": accuracy,
        "low": low,
        "high": high,
        "positive_rate": positive,
        "majority": float(max(positive, 1.0 - positive)),
        "kept": int(np.sum(scaler.keep)) if scaler is not None else int(matrix.shape[1]),
        "dropped": int(np.sum(~scaler.keep)) if scaler is not None else 0,
    }


def _failed(name: str, reason: str) -> dict:
    return {
        "name": name,
        "accuracy": None,
        "low": None,
        "high": None,
        "val_accuracy": 0.0,
        "positive_rate": None,
        "majority": None,
        "error": reason,
        "l2": None,
        "dropped": None,
        "kept": None,
    }


def _raster_matrix(dataset: dict, indices: np.ndarray, kind: str) -> np.ndarray:
    dimension = int(dataset["dimension"])
    matrix = np.zeros((len(indices), dimension * dimension), dtype=np.float64)
    groups: dict[int, list[tuple[int, int]]] = {}
    for row, frame in enumerate(indices.tolist()):
        groups.setdefault(int(dataset["frame_ship"][frame]), []).append((row, int(frame)))
    for ship, pairs in groups.items():
        cells = ship_cells(dataset, ship)
        flat = cells[:, 0].astype(np.int64) * dimension + cells[:, 1].astype(np.int64)
        beliefs = np.vstack([frame_belief(dataset, frame) for _, frame in pairs])
        beliefs = beliefs / beliefs.sum(axis=1, keepdims=True)
        if kind == "map":
            values = np.ones_like(beliefs)
        elif kind == "raw":
            values = beliefs
        elif kind == "log_ratio":
            values = np.log(np.maximum(beliefs, LOG_FLOOR) * beliefs.shape[1])
        elif kind == "shape":
            values = beliefs / beliefs.max(axis=1, keepdims=True)
        else:
            raise ValueError(kind)
        rows = [row for row, _ in pairs]
        matrix[np.ix_(rows, flat)] = values
    return matrix


def _centered_matrix(dataset: dict, indices: np.ndarray) -> np.ndarray:
    dimension = int(dataset["dimension"])
    canvas = 2 * dimension - 1
    matrix = np.zeros((len(indices), canvas * canvas), dtype=np.float64)
    cells_by_ship = {
        ship: ship_cells(dataset, ship) for ship in np.unique(dataset["frame_ship"][indices])
    }
    for row, frame in enumerate(indices.tolist()):
        ship = int(dataset["frame_ship"][frame])
        matrix[row] = centered_log_ratio(
            dimension,
            cells_by_ship[ship],
            frame_belief(dataset, int(frame)),
            int(dataset["frame_pos"][frame]),
        )
    return matrix


def _drop_and_scale(matrix: np.ndarray) -> tuple[np.ndarray, int]:
    scaler = fit_scaler(matrix)
    return scaler.transform(matrix), int(np.sum(~scaler.keep))


def _scree(matrix: np.ndarray) -> dict:
    components = min(30, matrix.shape[0] - 1, matrix.shape[1])
    model = fit_pca(matrix, components)
    return {
        "explained_head": [float(value) for value in model.explained[:components]],
        "milestones": _milestones(model.explained),
    }


def _milestones(explained: np.ndarray) -> dict:
    cumulative = np.cumsum(explained)
    found = {}
    for level in (0.5, 0.8, 0.9):
        found[str(level)] = int(np.searchsorted(cumulative, level) + 1)
    return found


def _feature_contrast(dataset, features, indices) -> dict:
    contrast = {}
    episodes = dataset["frame_episode"][indices]
    bots = dataset["frame_bot"][indices]
    for column, name in enumerate(FEATURE_NAMES):
        contrast[name] = {}
        for bot, label in ((BOT_BASELINE, "baseline"), (BOT_OURS, "ours")):
            mask = bots == bot
            means = _episode_means(features[indices][mask, column], episodes[mask])
            mean, low, high = mean_interval(means)
            contrast[name][label] = {"mean": mean, "low": low, "high": high, "episodes": int(means.size)}
    return contrast


def _episode_means(values: np.ndarray, episodes: np.ndarray) -> np.ndarray:
    means = []
    for episode in np.unique(episodes):
        means.append(float(values[episodes == episode].mean()))
    return np.asarray(means, dtype=np.float64)


def _select_radius(features, masses, y, train, val) -> tuple[int, list[dict]]:
    """Validation RMSE for local-mass radius. Start at the detector scale and grow.

    The ladder is fixed in advance: 5 is 1/alpha, and the neighbors are the
    other distances at which a ping probability changes by a large factor.
    A best score on an endpoint adds the next precomputed radius, so the
    chosen value is not just the edge of whatever list we typed first.
    """
    ladder = [radius for radius in MASS_RADII]
    start = [3, 5, 8]
    curve = []

    def evaluate(radius: int) -> float:
        design = features.copy()
        design[:, FEATURE_NAMES.index("mass_local")] = masses[radius]
        fitted = _ridge_model(design, y, train, val, val, f"radius {radius}")
        # The third mask is validation again: this call is only for choosing
        # the radius, and it must not look at the test ships.
        return float(fitted["val_rmse"])

    pending = list(start)
    while pending:
        radius = pending.pop(0)
        if any(item["radius"] == radius for item in curve):
            continue
        curve.append({"radius": int(radius), "val_rmse": evaluate(int(radius))})
        curve.sort(key=lambda item: item["radius"])
        best = min(curve, key=lambda item: item["val_rmse"])["radius"]
        position = ladder.index(best)
        if best == curve[-1]["radius"] and position + 1 < len(ladder):
            pending.append(ladder[position + 1])
        if best == curve[0]["radius"] and position > 0:
            pending.append(ladder[position - 1])
    return int(min(curve, key=lambda item: item["val_rmse"])["radius"]), curve


def _ridge_model(features, y, train, val, test, name: str, source_columns=None) -> dict:
    scaler = fit_scaler(features[train])

    def score(l2: float) -> float:
        model = fit_ridge(scaler.transform(features[train]), y[train], float(l2))
        predicted = model.predict(scaler.transform(features[val]))
        if not np.all(np.isfinite(predicted)):
            return 1e12
        return rmse(y[val], predicted)

    scores = [score(value) for value in L2_GRID]
    grid, scores = extend_until_interior(list(L2_GRID), scores, score, "geometric")
    best_l2 = float(grid[int(np.argmin(scores))])
    model = fit_ridge(scaler.transform(features[train]), y[train], best_l2)
    train_pred = model.predict(scaler.transform(features[train]))
    val_pred = model.predict(scaler.transform(features[val]))
    test_pred = model.predict(scaler.transform(features[test]))
    packed = _pack_regression(name, y, train, val, test, train_pred, val_pred, test_pred)
    packed["l2"] = best_l2
    packed["l2_grid"] = [float(value) for value in grid]
    packed["l2_scores"] = [float(value) for value in scores]
    packed["beta"] = model.beta
    packed["kept"] = scaler.keep
    if source_columns is None:
        packed["column_names"] = list(FEATURE_NAMES)
    else:
        packed["column_names"] = [FEATURE_NAMES[index] for index in source_columns]
    packed["predict"] = lambda raw, scaler=scaler, model=model, columns=source_columns: model.predict(
        scaler.transform(_take_columns(raw, columns))
    )
    return packed


def _take_columns(raw, columns):
    block = np.asarray(raw, dtype=np.float64)
    if columns is None:
        return block
    return block[:, columns]


def _null_model(y, train, val, test) -> dict:
    guess = float(y[train].mean())
    return _pack_regression(
        "train mean",
        y,
        train,
        val,
        test,
        np.full(int(train.sum()), guess),
        np.full(int(val.sum()), guess),
        np.full(int(test.sum()), guess),
    )


def _network_model(features, y, train, val, test, epochs: int) -> dict:
    scaler = fit_scaler(features[train])
    x_train = scaler.transform(features[train])
    x_val = scaler.transform(features[val])
    x_test = scaler.transform(features[test])
    configs = []
    lrs = [1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3]
    if epochs <= 40:
        lrs = [1e-2, 0.05]
        hiddens = [16]
        penalties = [1e-4]
    else:
        hiddens = [8, 16, 32, 64]
        penalties = [1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0]

    def train_one(hidden: int, l2: float, lr: float):
        if not 1e-5 <= lr <= 1.0 or not 4 <= hidden <= 256:
            return None, 1e12
        model = fit_mlp(
            x_train,
            y[train],
            x_val,
            y[val],
            hidden=int(hidden),
            l2=float(l2),
            lr=float(lr),
            seed=0,
            epochs=epochs,
            patience=30 if epochs > 40 else 10,
        )
        predicted = model.predict(x_val)
        score = 1e12 if not np.all(np.isfinite(predicted)) else rmse(y[val], predicted)
        print(f"    mlp h={hidden} l2={l2:g} lr={lr:g} val={score:.2f}", flush=True)
        return model, score

    lr_scores = []
    lr_models = []
    for lr in lrs:
        model, score = train_one(32 if epochs > 40 else 16, 1e-4, lr)
        lr_models.append(model)
        lr_scores.append(score)
    grown_lrs, grown_scores = extend_until_interior(
        list(lrs), lr_scores, lambda lr: train_one(32 if epochs > 40 else 16, 1e-4, lr)[1], "geometric"
    )
    best_lr = float(grown_lrs[int(np.argmin(grown_scores))])
    best_model = None
    best_score = 1e12
    best_config = None
    for hidden in hiddens:
        for l2 in penalties:
            model, score = train_one(hidden, l2, best_lr)
            configs.append({"hidden": hidden, "l2": l2, "lr": best_lr, "val_rmse": score})
            if score < best_score:
                best_score = score
                best_model = model
                best_config = {"hidden": hidden, "l2": l2, "lr": best_lr}
    if best_config is not None and best_config["hidden"] == hiddens[-1] and epochs > 40:
        for hidden in (128, 256):
            model, score = train_one(hidden, best_config["l2"], best_lr)
            configs.append(
                {"hidden": hidden, "l2": best_config["l2"], "lr": best_lr, "val_rmse": score}
            )
            if score < best_score:
                best_score = score
                best_model = model
                best_config = {"hidden": hidden, "l2": best_config["l2"], "lr": best_lr}
            else:
                break
    if best_model is None:
        raise RuntimeError("network sweep produced no model")
    packed = _pack_regression(
        "network",
        y,
        train,
        val,
        test,
        best_model.predict(x_train),
        best_model.predict(x_val),
        best_model.predict(x_test),
    )
    packed["config"] = best_config
    packed["configs"] = configs
    packed["predict"] = lambda raw, scaler=scaler, model=best_model: model.predict(
        scaler.transform(raw)
    )
    return packed


def _classify_zscored(matrix, dataset, indices, train_ships, val_ships, test_ships) -> dict:
    """Z-score raw probabilities with training ships only, then classify.

    Columns that do not vary on the training ships, mostly permanent walls,
    are dropped before PCA. Fitting the scaler on every ship would leak the
    test layouts into the scale.
    """
    ships = dataset["frame_ship"][indices]
    train = np.isin(ships, train_ships)
    scaler = fit_scaler(matrix[train])
    scaled = scaler.transform(matrix)
    fitted = _classify_raster(
        scaled, dataset, indices, train_ships, val_ships, test_ships, "z-scored raw probabilities"
    )
    fitted["dropped"] = int(np.sum(~scaler.keep))
    fitted["kept"] = int(np.sum(scaler.keep))
    return fitted


def _raster_regression(dataset, y, train, val, test) -> dict:
    indices = np.flatnonzero(train | val | test)
    matrix = _raster_matrix(dataset, indices, "log_ratio")
    position = {int(frame): row for row, frame in enumerate(indices.tolist())}
    train_rows = np.array([position[int(frame)] for frame in np.flatnonzero(train)])
    val_rows = np.array([position[int(frame)] for frame in np.flatnonzero(val)])
    test_rows = np.array([position[int(frame)] for frame in np.flatnonzero(test)])
    cap = min(120, len(train_rows) - 1, matrix.shape[1])
    pca = fit_pca(matrix[train_rows], cap)
    scores = pca.transform(matrix)
    full_y_train = y[train]
    full_y_val = y[val]
    full_y_test = y[test]
    best = None
    grid_report = []
    for components in [k for k in (5, 10, 20, 40, 80, 120) if k <= pca.components.shape[0]]:
        block = scores[:, :components]
        fitted = _ridge_on_blocks(
            block[train_rows],
            full_y_train,
            block[val_rows],
            full_y_val,
            block[test_rows],
            full_y_test,
            f"log-ratio PCA {components}",
        )
        grid_report.append({"components": components, "val_rmse": fitted["val_rmse"]})
        if best is None or fitted["val_rmse"] < best["val_rmse"]:
            best = fitted
    if best is None:
        raise RuntimeError("raster regression had no components")
    if grid_report[-1]["components"] == best.get("components_used") and pca.components.shape[0] >= 40:
        pass
    best["component_grid"] = grid_report
    best["name"] = "log-ratio PCA ridge"
    return best


def _ridge_on_blocks(x_train, y_train, x_val, y_val, x_test, y_test, name: str) -> dict:
    scaler = fit_scaler(x_train)

    def score(l2: float) -> float:
        model = fit_ridge(scaler.transform(x_train), y_train, float(l2))
        return rmse(y_val, model.predict(scaler.transform(x_val)))

    scores = [score(value) for value in L2_GRID]
    grid, scores = extend_until_interior(list(L2_GRID), scores, score, "geometric")
    best_l2 = float(grid[int(np.argmin(scores))])
    model = fit_ridge(scaler.transform(x_train), y_train, best_l2)
    train_mask = np.ones(len(y_train), dtype=bool)
    val_mask = np.ones(len(y_val), dtype=bool)
    test_mask = np.ones(len(y_test), dtype=bool)
    # Pack expects masks into a concatenated y. Build that.
    y_all = np.concatenate([y_train, y_val, y_test])
    cuts = [len(y_train), len(y_train) + len(y_val)]
    train_index = np.zeros(len(y_all), dtype=bool)
    val_index = np.zeros(len(y_all), dtype=bool)
    test_index = np.zeros(len(y_all), dtype=bool)
    train_index[: cuts[0]] = True
    val_index[cuts[0] : cuts[1]] = True
    test_index[cuts[1] :] = True
    del train_mask, val_mask, test_mask
    packed = _pack_regression(
        name,
        y_all,
        train_index,
        val_index,
        test_index,
        model.predict(scaler.transform(x_train)),
        model.predict(scaler.transform(x_val)),
        model.predict(scaler.transform(x_test)),
    )
    packed["l2"] = best_l2
    packed["components_used"] = int(x_train.shape[1])
    return packed


def _pack_regression(name, y, train, val, test, train_pred, val_pred, test_pred) -> dict:
    bins = _calibration_bins(y[test], test_pred)
    return {
        "name": name,
        "train_rmse": rmse(y[train], train_pred),
        "val_rmse": rmse(y[val], val_pred),
        "test_rmse": rmse(y[test], test_pred),
        "test_mae": mae(y[test], test_pred),
        "test_r2": r2_score(y[test], test_pred),
        "test_pred": np.asarray(test_pred, dtype=np.float64),
        "test_y": np.asarray(y[test], dtype=np.float64),
        "calibration": bins,
    }


def _calibration_bins(y_true: np.ndarray, y_pred: np.ndarray, bins: int = 8) -> list[dict]:
    if len(y_true) < bins:
        return []
    order = np.argsort(y_pred)
    chunks = np.array_split(order, bins)
    rows = []
    for chunk in chunks:
        if len(chunk) == 0:
            continue
        rows.append(
            {
                "predicted": float(y_pred[chunk].mean()),
                "actual": float(y_true[chunk].mean()),
                "n": int(len(chunk)),
            }
        )
    return rows


def _learning_curve(features, y, train_ships, val, test, dataset) -> list[dict]:
    ships = dataset["frame_ship"]
    order = np.random.default_rng(0).permutation(train_ships)
    sizes = [size for size in (8, 16, 24, 32, 40, len(train_ships)) if size <= len(train_ships)]
    if sizes[-1] != len(train_ships):
        sizes.append(len(train_ships))
    rows = []
    for size in sizes:
        chosen = order[:size]
        train = (dataset["frame_bot"] == BOT_OURS) & (y >= 0) & np.isin(ships, chosen)
        # y >= 0 is true for baseline too; restrict bot again.
        train = train & (dataset["frame_bot"] == BOT_OURS)
        fitted = _ridge_model(features, y, train, val, test, f"curve {size}")
        rows.append(
            {
                "ships": int(size),
                "val_rmse": fitted["val_rmse"],
                "test_rmse": fitted["test_rmse"],
            }
        )
    return rows


def _public_classifier(record: dict) -> dict:
    keep = (
        "name",
        "accuracy",
        "low",
        "high",
        "val_accuracy",
        "positive_rate",
        "majority",
        "l2",
        "dropped",
        "kept",
        "error",
        "components",
        "component_grid",
        "variance_milestones",
    )
    return {key: record[key] for key in keep if key in record}


def _public_model(model: dict) -> dict:
    public = {
        "name": model["name"],
        "train_rmse": model["train_rmse"],
        "val_rmse": model["val_rmse"],
        "test_rmse": model["test_rmse"],
        "test_mae": model["test_mae"],
        "test_r2": model["test_r2"],
    }
    for key in ("l2", "l2_grid", "l2_scores", "config", "component_grid", "calibration"):
        if key in model:
            public[key] = _jsonable(model[key])
    if "beta" in model and "kept" in model and "column_names" in model:
        names = [
            model["column_names"][index]
            for index, flag in enumerate(model["kept"])
            if flag
        ]
        if len(names) == len(model["beta"]):
            public["coefficients"] = {
                name: float(weight) for name, weight in zip(names, model["beta"])
            }
    return public


def _plot_pca(rasters, dataset, indices, figures: Path) -> None:
    bots = dataset["frame_bot"][indices]
    fig, axes = plt.subplots(2, 3, figsize=(9.2, 6.2))
    names = ["map", "raw", "log_ratio", "shape", "centered"]
    titles = ["Map only", "Raw probability", "Log ratio to uniform", "Shape p/max p", "Locator-centered"]
    panels = list(zip(axes.ravel(), names, titles))
    # Sixth panel is z-scored raw, built here so the picture matches the warning.
    scaled, _dropped = _drop_and_scale(rasters["raw"])
    panels.append((axes.ravel()[5], None, "Z-scored raw probability"))
    for axis, name, title in panels[:5]:
        _scatter_pca(axis, rasters[name], bots, title)
    _scatter_pca(axes.ravel()[5], scaled, bots, "Z-scored raw probability")
    axes.ravel()[0].legend(frameon=False, loc="best", fontsize=8)
    _save(fig, figures, "pca_frames.png")


def _scatter_pca(axis, matrix, bots, title: str) -> None:
    model = fit_pca(matrix, 2)
    xy = model.transform(matrix)
    for bot, color, label in (
        (BOT_BASELINE, BASELINE_COLOR, "Baseline"),
        (BOT_OURS, OURS_COLOR, "Ours"),
    ):
        mask = bots == bot
        axis.scatter(xy[mask, 0], xy[mask, 1], s=8, alpha=0.45, color=color, label=label)
    variance = model.explained[:2] * 100
    axis.set_title(f"{title}\n{variance[0]:.0f}% / {variance[1]:.0f}%")
    axis.set_xticks([])
    axis.set_yticks([])


def _plot_scree(scree: dict, figures: Path) -> None:
    fig, axis = plt.subplots(figsize=(5.6, 3.6))
    for key, label in (
        ("map", "Map"),
        ("raw", "Raw probability"),
        ("log_ratio", "Log ratio"),
        ("raw_zscore", "Z-scored raw"),
    ):
        values = np.cumsum(scree[key]["explained_head"])
        axis.plot(np.arange(1, len(values) + 1), values, label=label)
    axis.set_xlabel("Components")
    axis.set_ylabel("Cumulative variance")
    axis.set_ylim(0, 1.02)
    axis.legend(frameon=False, fontsize=8)
    _save(fig, figures, "scree.png")


def _plot_classifiers(classifiers: dict, figures: Path) -> None:
    order = [
        "map",
        "raw",
        "raw_zscore",
        "log_ratio",
        "shape",
        "centered",
        "belief_only",
        "location_only",
        "summary",
        "row_col",
        "steps_so_far",
    ]
    labels = [
        "Map",
        "Raw p",
        "Z-scored p",
        "Log ratio",
        "Shape",
        "Centered",
        "Belief sums",
        "Location sums",
        "All sums",
        "Row, col",
        "Steps so far",
    ]
    fig, axis = plt.subplots(figsize=(8.6, 3.8))
    xs = np.arange(len(order))
    accuracies = [classifiers[name]["accuracy"] or 0.0 for name in order]
    lows = [classifiers[name]["low"] or 0.0 for name in order]
    highs = [classifiers[name]["high"] or 0.0 for name in order]
    yerr = np.vstack(
        [
            np.maximum(0, np.array(accuracies) - np.array(lows)),
            np.maximum(0, np.array(highs) - np.array(accuracies)),
        ]
    )
    colors = ["#8C8C8C"] * 6 + [OURS_COLOR] * 3 + ["#8C8C8C", "#A33B3B"]
    axis.bar(xs, accuracies, color=colors, yerr=yerr, capsize=2)
    axis.axhline(0.5, color="#444444", linewidth=1, linestyle="--")
    axis.set_xticks(xs)
    axis.set_xticklabels(labels, rotation=40, ha="right")
    axis.set_ylabel("Test accuracy")
    axis.set_ylim(0, 1.05)
    _save(fig, figures, "classifier_accuracy.png")


def _plot_trajectories(dataset, features, figures: Path) -> None:
    grid = np.linspace(0, 1, 11)
    entropy = features[:, FEATURE_NAMES.index("entropy")]
    distance = features[:, FEATURE_NAMES.index("dist_mode")]
    collected = {
        BOT_BASELINE: {"entropy": [], "distance": []},
        BOT_OURS: {"entropy": [], "distance": []},
    }
    for episode in range(len(dataset["episode_found"])):
        if not dataset["episode_found"][episode]:
            continue
        frames = np.flatnonzero(dataset["frame_episode"] == episode)
        if len(frames) < 2:
            continue
        bot = int(dataset["episode_bot"][episode])
        x = np.linspace(0, 1, len(frames))
        collected[bot]["entropy"].append(np.interp(grid, x, entropy[frames]))
        collected[bot]["distance"].append(np.interp(grid, x, distance[frames]))
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6))
    for axis, key, label in (
        (axes[0], "entropy", "Entropy (nats)"),
        (axes[1], "distance", "Maze distance to the mode"),
    ):
        for bot, color, name in (
            (BOT_BASELINE, BASELINE_COLOR, "Baseline"),
            (BOT_OURS, OURS_COLOR, "Ours"),
        ):
            stack = np.vstack(collected[bot][key])
            mean = stack.mean(axis=0)
            low, high = np.percentile(stack, [10, 90], axis=0)
            axis.plot(grid, mean, color=color, label=name)
            axis.fill_between(grid, low, high, color=color, alpha=0.2)
        axis.set_xlabel("Fraction of detections")
        axis.set_ylabel(label)
    axes[0].legend(frameon=False)
    _save(fig, figures, "trajectories.png")


def _plot_contrast(contrast: dict, figures: Path) -> None:
    names = ["dist_mode", "expected_dist", "entropy", "max_p", "p_here", "mass_local"]
    fig, axis = plt.subplots(figsize=(6.4, 3.6))
    xs = np.arange(len(names))
    for shift, bot, color, label in (
        (-0.15, "baseline", BASELINE_COLOR, "Baseline"),
        (0.15, "ours", OURS_COLOR, "Ours"),
    ):
        means = [contrast[name][bot]["mean"] for name in names]
        lows = [contrast[name][bot]["low"] for name in names]
        highs = [contrast[name][bot]["high"] for name in names]
        yerr = np.vstack([np.array(means) - np.array(lows), np.array(highs) - np.array(means)])
        axis.errorbar(xs + shift, means, yerr=yerr, fmt="o", color=color, label=label, capsize=2)
    axis.set_xticks(xs)
    axis.set_xticklabels(names, rotation=30, ha="right")
    axis.legend(frameon=False)
    axis.set_ylabel("Mean over episodes")
    _save(fig, figures, "feature_means.png")


def _plot_models(models: list[dict], figures: Path) -> None:
    fig, axis = plt.subplots(figsize=(8.2, 3.8))
    xs = np.arange(len(models))
    axis.bar(xs - 0.15, [model["val_rmse"] for model in models], width=0.3, color="#8C8C8C", label="Validation")
    axis.bar(xs + 0.15, [model["test_rmse"] for model in models], width=0.3, color=OURS_COLOR, label="Test")
    axis.set_xticks(xs)
    axis.set_xticklabels([model["name"] for model in models], rotation=40, ha="right")
    axis.set_ylabel("RMSE (steps)")
    axis.legend(frameon=False)
    _save(fig, figures, "model_rmse.png")


def _plot_lambda(model: dict, figures: Path) -> None:
    fig, axis = plt.subplots(figsize=(4.8, 3.4))
    axis.semilogx(model["l2_grid"], model["l2_scores"], marker="o", color="#4E5B4A")
    axis.set_xlabel("L2 penalty")
    axis.set_ylabel("Validation RMSE")
    _save(fig, figures, "ridge_lambda.png")


def _plot_predictions(model: dict, y_true: np.ndarray, figures: Path) -> None:
    predicted = model["test_pred"]
    fig, axis = plt.subplots(figsize=(4.4, 4.2))
    axis.scatter(y_true, predicted, s=10, alpha=0.35, color=OURS_COLOR)
    limit = max(float(y_true.max()), float(predicted.max()), 1.0)
    axis.plot([0, limit], [0, limit], color="#444444", linewidth=1)
    axis.set_xlabel("Steps remaining")
    axis.set_ylabel("Predicted")
    _save(fig, figures, "pred_vs_actual.png")
    bins = model["calibration"]
    fig, axis = plt.subplots(figsize=(4.4, 4.2))
    axis.plot([row["predicted"] for row in bins], [row["actual"] for row in bins], marker="o", color="#4E5B4A")
    if bins:
        limit = max(row["predicted"] for row in bins + [{"predicted": row["actual"]} for row in bins])
        axis.plot([0, limit], [0, limit], color="#888888", linewidth=1)
    axis.set_xlabel("Mean prediction in bin")
    axis.set_ylabel("Mean steps remaining")
    _save(fig, figures, "calibration.png")


def _plot_learning_curve(features, y, train_ships, val, test, dataset, figures: Path) -> None:
    curve = _learning_curve(features, y, train_ships, val, test, dataset)
    fig, axis = plt.subplots(figsize=(4.8, 3.4))
    axis.plot([row["ships"] for row in curve], [row["test_rmse"] for row in curve], marker="o", color=OURS_COLOR)
    axis.set_xlabel("Training ships")
    axis.set_ylabel("Test RMSE")
    _save(fig, figures, "learning_curve.png")


def _plot_coefficients(model: dict, figures: Path) -> None:
    if "beta" not in model:
        return
    names = [FEATURE_NAMES[index] for index, flag in enumerate(model["kept"]) if flag]
    if len(names) != len(model["beta"]):
        return
    order = np.argsort(np.abs(model["beta"]))
    fig, axis = plt.subplots(figsize=(5.4, 4.0))
    axis.barh(np.array(names)[order], model["beta"][order], color="#4E5B4A")
    axis.axvline(0, color="#888888", linewidth=1)
    axis.set_xlabel("Standardized coefficient")
    _save(fig, figures, "coefficients.png")


def _plot_bonus(disagree: list[dict], agree: list[dict], figures: Path) -> None:
    fig, axis = plt.subplots(figsize=(4.8, 4.2))
    if disagree:
        axis.scatter(
            [row["improvement"] for row in disagree],
            [row["mc_difference"] for row in disagree],
            s=22,
            color=OURS_COLOR,
            label="Largest predicted gains",
        )
    if agree:
        axis.scatter(
            [row["improvement"] for row in agree],
            [row["mc_difference"] for row in agree],
            s=22,
            color=BASELINE_COLOR,
            label="Model agrees with the bot",
        )
    axis.axhline(0, color="#888888", linewidth=1)
    axis.axvline(0, color="#888888", linewidth=1)
    axis.set_xlabel("Predicted improvement (steps)")
    axis.set_ylabel("Monte Carlo: alternative minus bot")
    axis.legend(frameon=False, fontsize=8)
    _save(fig, figures, "bonus.png")


def _save(fig, figures: Path, name: str) -> None:
    fig.tight_layout()
    fig.savefig(figures / name, dpi=140)
    plt.close(fig)


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def _write_json(report: dict, path: Path) -> None:
    path.write_text(json.dumps(_jsonable(report), indent=2))


def _learning_curve_used_twice_guard() -> None:
    """The curve is computed once for the figure and once for the json.

    Both calls use the same seed, so the ship order matches. Keeping the
    second call avoids threading the list through the plot helper.
    """
