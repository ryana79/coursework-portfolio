"""Checks for Project 3 recording, encodings, and the fits we wrote ourselves."""

from __future__ import annotations

import random
import unittest

import numpy as np

from fire_ship.core import Ship, generate_ship
from lost_bot.policies import run_baseline_b, run_expected_b
from lost_bot.search import ShipMap, uniform_belief
from project3.dataset import generate, rebuild_map, save_dataset, load_dataset
from project3.features import (
    FEATURE_NAMES,
    candidate_features,
    centered_log_ratio,
    clean_belief,
    evenly_spaced,
    frame_features,
    raster,
)
from project3.models import (
    Scaler,
    clustered_rate,
    extend_until_interior,
    fit_logistic,
    fit_mlp,
    fit_pca,
    fit_ridge,
    fit_scaler,
    rmse,
    split_ships,
)
from project3.models import _mlp_grads
from project3.record import (
    RecordedEpisode,
    record_baseline_b,
    record_expected_b,
    rollout_sense_first,
)


def _line() -> ShipMap:
    cells = {(0, 0), (0, 1), (0, 2)}
    return ShipMap(Ship(3, frozenset(cells), 0, 0))


class RecordingTests(unittest.TestCase):
    def test_our_recording_matches_the_project2_bot(self) -> None:
        ship_map = ShipMap(generate_ship(10, random.Random(7)))
        start, lost = random.Random(8).sample(range(len(ship_map.cells)), 2)
        original = run_expected_b(
            ship_map, start, lost, 0.2, 1.0, random.Random(4), random.Random(5)
        )
        recorded = record_expected_b(
            ship_map, start, lost, 0.2, 1.0, random.Random(4), random.Random(5)
        )
        self.assertEqual(recorded.moves, original.moves)
        self.assertEqual(recorded.detects, original.detects)
        self.assertEqual(recorded.found, original.found)
        self.assertEqual(len(recorded.positions), recorded.detects)
        if recorded.found:
            self.assertEqual(int(recorded.remaining[-1]), 0)
            self.assertGreaterEqual(int(recorded.remaining.min()), 0)
            self.assertTrue(
                np.all(recorded.remaining + recorded.moves_so_far == recorded.moves)
            )

    def test_baseline_recording_matches_and_senses_on_the_mode(self) -> None:
        ship_map = ShipMap(generate_ship(10, random.Random(9)))
        start, lost = random.Random(3).sample(range(len(ship_map.cells)), 2)
        original = run_baseline_b(
            ship_map, start, lost, 0.2, 1.0, random.Random(1), random.Random(2)
        )
        recorded = record_baseline_b(
            ship_map, start, lost, 0.2, 1.0, random.Random(1), random.Random(2)
        )
        self.assertEqual((recorded.moves, recorded.detects, recorded.found), (original.moves, original.detects, original.found))
        mode_column = FEATURE_NAMES.index("dist_mode")
        distances = [
            frame_features(ship_map, belief, int(position), 0.2)[mode_column]
            for belief, position in zip(recorded.beliefs, recorded.positions)
        ]
        self.assertTrue(np.all(np.asarray(distances) == 0.0))

    def test_our_bot_sometimes_senses_off_the_mode(self) -> None:
        mode_column = FEATURE_NAMES.index("dist_mode")
        saw_detour = False
        for seed in range(6):
            ship_map = ShipMap(generate_ship(16, random.Random(seed)))
            start, lost = random.Random(seed + 20).sample(range(len(ship_map.cells)), 2)
            recorded = record_expected_b(
                ship_map, start, lost, 0.2, 1.0, random.Random(seed + 30), random.Random(seed + 40)
            )
            for belief, position in zip(recorded.beliefs, recorded.positions):
                distance = frame_features(ship_map, belief, int(position), 0.2)[mode_column]
                if distance > 0:
                    saw_detour = True
                    break
            if saw_detour:
                break
        self.assertTrue(saw_detour)

    def test_unfinished_labels_are_censored(self) -> None:
        episode = RecordedEpisode(
            moves=4,
            detects=1,
            found=False,
            positions=np.array([0]),
            origins=np.array([0]),
            targets=np.array([0]),
            walked=np.array([0]),
            moves_so_far=np.array([4]),
            beliefs=np.ones((1, 1), dtype=np.float32),
        )
        self.assertEqual(int(episode.remaining[0]), -1)

    def test_forced_sense_on_a_certain_cell_is_just_the_walk(self) -> None:
        ship_map = _line()
        belief = np.array([0.0, 0.0, 1.0])
        steps, found = rollout_sense_first(
            ship_map,
            origin=0,
            belief=belief,
            target=2,
            lost=2,
            alpha=0.2,
            move_cost=1.0,
            detect_rng=random.Random(0),
            policy_rng=random.Random(1),
        )
        self.assertTrue(found)
        self.assertEqual(steps, 2)
        steps, found = rollout_sense_first(
            ship_map, 1, np.array([0.0, 1.0, 0.0]), 1, 1, 0.2, 1.0,
            random.Random(0), random.Random(1),
        )
        self.assertTrue(found)
        self.assertEqual(steps, 0)


class EncodingTests(unittest.TestCase):
    def test_uniform_log_ratio_is_zero_and_shape_is_the_map(self) -> None:
        ship_map = _line()
        cells = np.array(ship_map.cells, dtype=np.int16)
        belief = uniform_belief(3)
        self.assertTrue(np.allclose(raster(3, cells, belief, "log_ratio"), 0.0))
        self.assertTrue(np.array_equal(raster(3, cells, belief, "shape"), raster(3, cells, belief, "map")))
        centered = centered_log_ratio(3, cells, belief, position=0)
        self.assertTrue(np.allclose(centered, 0.0))

    def test_ruled_out_cell_is_not_encoded_as_a_wall(self) -> None:
        ship_map = _line()
        cells = np.array(ship_map.cells, dtype=np.int16)
        belief = np.array([0.0, 1.0, 0.0])
        grid = raster(3, cells, belief, "log_ratio").reshape(3, 3)
        # (0, 0) is open and ruled out, so it is largely negative. A wall
        # coordinate such as (1, 1) stays 0.
        self.assertLess(grid[0, 0], -1.0)
        self.assertEqual(grid[1, 1], 0.0)
        self.assertGreater(grid[0, 1], 0.0)

    def test_spike_and_uniform_summaries_match_the_hand_calculation(self) -> None:
        ship_map = _line()
        spike = frame_features(ship_map, np.array([0.0, 0.0, 1.0]), position=2, alpha=0.2)
        by_name = dict(zip(FEATURE_NAMES, spike))
        self.assertAlmostEqual(by_name["entropy"], 0.0)
        self.assertAlmostEqual(by_name["max_p"], 1.0)
        self.assertAlmostEqual(by_name["log_n_eff"], 0.0)
        self.assertAlmostEqual(by_name["dist_mode"], 0.0)
        self.assertAlmostEqual(by_name["expected_dist"], 0.0)
        self.assertAlmostEqual(by_name["p_here"], 1.0)
        self.assertAlmostEqual(by_name["sense_ping_prob"], 0.0)
        self.assertAlmostEqual(by_name["spread"], 0.0)
        self.assertAlmostEqual(by_name["mass_local"], 1.0)

        uniform = frame_features(ship_map, uniform_belief(3), position=0, alpha=np.log(2.0))
        by_name = dict(zip(FEATURE_NAMES, uniform))
        self.assertAlmostEqual(by_name["entropy"], np.log(3.0))
        self.assertAlmostEqual(by_name["max_p"], 1.0 / 3.0)
        self.assertAlmostEqual(by_name["log_n_eff"], np.log(3.0))
        self.assertAlmostEqual(by_name["dist_mode"], 0.0)
        self.assertAlmostEqual(by_name["expected_dist"], 1.0)
        self.assertAlmostEqual(by_name["p_here"], 1.0 / 3.0)
        # Distance 1 pings with probability 1, distance 2 with probability 1/2.
        self.assertAlmostEqual(by_name["sense_ping_prob"], (1.0 + 0.5) / 3.0)
        ship_map = ShipMap(generate_ship(8, random.Random(2)))
        belief = uniform_belief(len(ship_map.cells))
        belief[1] = 4.0
        belief = belief / belief.sum()
        position = len(ship_map.cells) // 3
        row = frame_features(ship_map, belief, position, 0.2, mass_radius=4.0)
        full = candidate_features(ship_map, belief, 0.2, mass_radius=4.0)[position]
        self.assertTrue(np.allclose(row, full))

    def test_a_short_belief_is_renormalized_and_an_empty_one_is_rejected(self) -> None:
        cleaned = clean_belief(np.array([1.0, 1.0]))
        self.assertTrue(np.allclose(cleaned, [0.5, 0.5]))
        with self.assertRaises(ValueError):
            clean_belief(np.array([0.0, 0.0]))

    def test_even_spacing_keeps_endpoints_and_short_episodes(self) -> None:
        self.assertEqual(evenly_spaced(3, 8), [0, 1, 2])
        chosen = evenly_spaced(10, 4)
        self.assertEqual(chosen[0], 0)
        self.assertEqual(chosen[-1], 9)
        self.assertLessEqual(len(chosen), 4)
        self.assertEqual(evenly_spaced(0, 4), [])

    def test_scaler_drops_constant_columns(self) -> None:
        matrix = np.array([[1.0, 0.0, 2.0], [3.0, 0.0, 4.0], [5.0, 0.0, 6.0]])
        scaler = fit_scaler(matrix)
        self.assertEqual(scaler.keep.tolist(), [True, False, True])
        transformed = scaler.transform(matrix)
        self.assertEqual(transformed.shape, (3, 2))
        self.assertTrue(np.allclose(transformed.mean(axis=0), 0.0))

    def test_locator_centered_canvas_holds_the_whole_ship(self) -> None:
        ship_map = ShipMap(generate_ship(12, random.Random(1)))
        cells = np.array(ship_map.cells, dtype=np.int16)
        belief = uniform_belief(len(cells))
        belief[0] = 0.5
        belief = belief / belief.sum()
        for position in (0, len(cells) // 2, len(cells) - 1):
            centered_log_ratio(12, cells, belief, position)


class ModelTests(unittest.TestCase):
    def test_ridge_recovers_a_linear_function_and_shrinks(self) -> None:
        rng = np.random.default_rng(0)
        features = rng.normal(size=(300, 2))
        features -= features.mean(axis=0)
        target = 3.0 * features[:, 0] - 2.0 * features[:, 1] + 1.5
        model = fit_ridge(features, target, l2=0.0)
        self.assertAlmostEqual(model.intercept, 1.5, places=5)
        self.assertAlmostEqual(model.beta[0], 3.0, places=5)
        self.assertAlmostEqual(model.beta[1], -2.0, places=5)
        shrunk = fit_ridge(features, target, l2=10.0)
        self.assertLess(np.linalg.norm(shrunk.beta), np.linalg.norm(model.beta))

    def test_pca_finds_a_planted_direction(self) -> None:
        rng = np.random.default_rng(1)
        direction = np.array([1.0, 0.0, 0.0])
        coefficients = rng.normal(size=80)
        noise = 0.01 * rng.normal(size=(80, 3))
        matrix = coefficients[:, None] * direction + noise
        model = fit_pca(matrix, components=1)
        recovered = model.components[0]
        self.assertGreater(abs(float(recovered @ direction)), 0.99)
        self.assertGreater(model.explained[0], 0.9)

    def test_logistic_separates_and_a_large_penalty_shrinks_weights(self) -> None:
        rng = np.random.default_rng(2)
        negative = rng.normal(loc=-2.0, scale=0.3, size=(40, 2))
        positive = rng.normal(loc=2.0, scale=0.3, size=(40, 2))
        features = np.vstack([negative, positive])
        labels = np.array([0] * 40 + [1] * 40)
        model = fit_logistic(features, labels, l2=1e-3)
        predictions = model.predict(features)
        self.assertGreaterEqual(float((predictions == labels).mean()), 0.95)
        heavy = fit_logistic(features, labels, l2=100.0)
        self.assertLess(np.linalg.norm(heavy.weights), np.linalg.norm(model.weights))

    def test_mlp_gradient_matches_a_finite_difference(self) -> None:
        rng = np.random.default_rng(3)
        features = rng.normal(size=(6, 3))
        target = rng.normal(size=6)
        w1 = rng.normal(size=(3, 4))
        b1 = rng.normal(size=4)
        w2 = rng.normal(size=4)
        b2 = 0.3
        l2 = 0.2
        grads = _mlp_grads(features, target, w1, b1, w2, b2, l2)

        def loss(weight_in, bias_in, weight_out, bias_out) -> float:
            hidden = np.maximum(features @ weight_in + bias_in, 0.0)
            predicted = hidden @ weight_out + bias_out
            residual = predicted - target
            penalty = np.sum(weight_in * weight_in) + np.sum(weight_out * weight_out)
            return 0.5 * float(np.mean(residual * residual)) + 0.5 * l2 * float(penalty)

        base = loss(w1, b1, w2, b2)
        step = 1e-6
        w1_perturbed = w1.copy()
        w1_perturbed[1, 2] += step
        numerical = (loss(w1_perturbed, b1, w2, b2) - base) / step
        self.assertAlmostEqual(numerical, float(grads[0][1, 2]), places=4)

    def test_mlp_fits_a_quadratic_better_than_a_flat_guess(self) -> None:
        rng = np.random.default_rng(4)
        features = rng.uniform(-1.0, 1.0, size=(200, 1))
        target = features[:, 0] ** 2
        cut = 150
        model = fit_mlp(
            features[:cut],
            target[:cut],
            features[cut:],
            target[cut:],
            hidden=16,
            l2=1e-6,
            lr=0.05,
            seed=0,
            epochs=200,
            patience=40,
        )
        self.assertLess(rmse(target[cut:], model.predict(features[cut:])), 0.15)

    def test_penalty_grid_grows_past_an_endpoint(self) -> None:
        grid = [1.0, 10.0, 100.0]
        scores = [3.0, 2.0, 0.5]

        def score(value: float) -> float:
            return {1000.0: 0.1, 10000.0: 0.4, 0.1: 4.0}.get(value, 9.0)

        grown, grown_scores = extend_until_interior(grid, scores, score, "geometric", limit=3)
        best = grown[int(np.argmin(grown_scores))]
        self.assertGreater(best, 100.0)
        self.assertLess(best, grown[-1])

    def test_ship_split_is_a_partition_and_the_interval_resamples_ships(self) -> None:
        train, val, test = split_ships(10, 6, 2, seed=1)
        self.assertEqual(len(set(train) | set(val) | set(test)), 10)
        self.assertEqual(len(set(train) & set(val) & set(test)), 0)
        correct = np.array([1, 1, 0, 0, 1, 0], dtype=float)
        groups = np.array([0, 0, 1, 1, 2, 2])
        point, low, high = clustered_rate(correct, groups, n_boot=200, seed=0)
        self.assertAlmostEqual(point, 0.5)
        self.assertLessEqual(low, point)
        self.assertGreaterEqual(high, point)


class DatasetTests(unittest.TestCase):
    def test_roundtrip_and_zero_move_cost_is_rejected(self) -> None:
        dataset = generate(ships=3, placements=1, dimension=8, seed=11, workers=1)
        self.assertEqual(dataset["n_ships"], 3)
        self.assertEqual(len(dataset["episode_bot"]), 6)
        self.assertTrue(np.all(dataset["episode_found"]))
        ship_map = rebuild_map(dataset, 0)
        self.assertEqual(len(ship_map.cells), int(dataset["ship_offsets"][1]))
        path = __import__("pathlib").Path("results_p3") / "_roundtrip.npz"
        save_dataset(dataset, path)
        loaded = load_dataset(path)
        self.assertEqual(int(loaded["n_ships"]), 3)
        self.assertEqual(int(loaded["frame_remaining"].shape[0]), int(dataset["frame_remaining"].shape[0]))
        path.unlink()
        with self.assertRaises(ValueError):
            generate(ships=3, placements=1, dimension=8, move_cost=0.0, workers=1)


if __name__ == "__main__":
    unittest.main()
