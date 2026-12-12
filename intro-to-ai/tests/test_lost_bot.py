"""Checks for the Project 2 detector updates and search policies."""

from __future__ import annotations

import math
import random
import unittest

import numpy as np

from fire_ship.core import Ship, generate_ship
from lost_bot.policies import (
    _belief_branch,
    choose_type_a,
    choose_type_b,
    future_search_cost,
    run_baseline_a,
    run_baseline_b,
    run_expected_a,
    run_expected_b,
    type_a_score,
)
from lost_bot.search import (
    ShipMap,
    observe_type_b,
    ping_probability,
    uniform_belief,
    update_type_a,
    update_type_b,
)


def _line_map() -> tuple[ShipMap, int, int, int]:
    """Three open cells in a row: (0,0), (0,1), (0,2)."""
    cells = {(0, 0), (0, 1), (0, 2)}
    ship = Ship(3, frozenset(cells), 0, 0)
    ship_map = ShipMap(ship)
    return (
        ship_map,
        ship_map.index[(0, 0)],
        ship_map.index[(0, 1)],
        ship_map.index[(0, 2)],
    )


class DetectorUpdateTests(unittest.TestCase):
    def test_type_a_ping_keeps_the_square_and_drops_the_sensor(self) -> None:
        cells = [(0, 0), (0, 1), (1, 1), (2, 2)]
        possible = set(range(len(cells)))
        sensor = cells.index((0, 0))
        updated = update_type_a(possible, sensor, cells, radius=1, outcome="ping")
        # Radius 1 around (0, 0) covers (0, 1) and (1, 1). (2, 2) is outside.
        # The sensor cell is removed because the result was a ping, not "found".
        self.assertEqual(
            {cells[index] for index in updated},
            {(0, 1), (1, 1)},
        )

    def test_type_a_silence_drops_the_square(self) -> None:
        cells = [(0, 0), (0, 1), (2, 2)]
        updated = update_type_a(
            set(range(3)),
            sensor=0,
            cells=cells,
            radius=1,
            outcome="silent",
        )
        self.assertEqual({cells[index] for index in updated}, {(2, 2)})

    def test_type_b_neighbor_always_pings_and_bayes_matches_the_hand_calc(self) -> None:
        ship_map, a, b, c = _line_map()
        alpha = math.log(2.0)
        self.assertAlmostEqual(ping_probability(alpha, 1.0), 1.0)
        self.assertAlmostEqual(ping_probability(alpha, 2.0), 0.5)

        belief = uniform_belief(3)
        ping = update_type_b(belief, a, ship_map.euclid[a], alpha, "ping")
        self.assertAlmostEqual(ping[a], 0.0)
        self.assertAlmostEqual(ping[b], 2.0 / 3.0)
        self.assertAlmostEqual(ping[c], 1.0 / 3.0)

        silent = update_type_b(belief, a, ship_map.euclid[a], alpha, "silent")
        self.assertAlmostEqual(silent[c], 1.0)
        self.assertAlmostEqual(silent[a] + silent[b], 0.0)

        misses = [
            observe_type_b((0, 0), (0, 1), alpha, random.Random(i))
            for i in range(20)
        ]
        self.assertTrue(all(outcome == "ping" for outcome in misses))

    def test_k0_expected_policy_picks_a_nearest_possible_cell(self) -> None:
        ship = generate_ship(12, random.Random(3))
        ship_map = ShipMap(ship)
        possible = set(range(len(ship_map.cells)))
        possible.remove(0)
        choice = choose_type_a(
            ship_map,
            possible,
            position=4,
            radius=0,
            move_cost=1.0,
            rng=random.Random(1),
        )
        distances = ship_map.graph[4]
        nearest = min(int(distances[index]) for index in possible)
        self.assertEqual(int(distances[choice]), nearest)
        self.assertIn(choice, possible)


class SearchTests(unittest.TestCase):
    def test_every_policy_finds_the_bot_and_the_cost_identity_holds(self) -> None:
        ship = generate_ship(15, random.Random(8))
        ship_map = ShipMap(ship)
        start = 0
        lost = len(ship_map.cells) // 2
        runners = [
            run_baseline_a(ship_map, start, lost, 1, 1.0, random.Random(1)),
            run_expected_a(ship_map, start, lost, 1, 1.0, random.Random(1)),
            run_baseline_b(
                ship_map, start, lost, 0.4, 1.0, random.Random(1), random.Random(2)
            ),
            run_expected_b(
                ship_map, start, lost, 0.4, 1.0, random.Random(2)
            ),
        ]
        for result in runners:
            self.assertTrue(result.found)
            self.assertGreaterEqual(result.detects, 1)
            self.assertAlmostEqual(
                result.cost, result.moves + 0.5 * result.detects
            )

    def test_free_movement_does_not_charge_steps(self) -> None:
        ship = generate_ship(12, random.Random(4))
        ship_map = ShipMap(ship)
        paid = run_expected_a(
            ship_map, 0, 5, 1, 1.0, random.Random(1)
        )
        free = run_expected_a(
            ship_map, 0, 5, 1, 0.0, random.Random(1)
        )
        self.assertTrue(paid.found and free.found)
        self.assertAlmostEqual(free.cost, 0.5 * free.detects)
        self.assertNotEqual(paid.moves + free.moves, 0)

    def test_probabilities_stay_normalized_after_a_string_of_misses(self) -> None:
        ship_map, a, b, _c = _line_map()
        belief = uniform_belief(3)
        alpha = 0.3
        belief = update_type_b(belief, a, ship_map.euclid[a], alpha, "silent")
        belief = update_type_b(belief, b, ship_map.euclid[b], alpha, "ping")
        self.assertAlmostEqual(float(belief.sum()), 1.0)
        self.assertTrue(np.all(belief >= -1e-15))


class EdgeCaseTests(unittest.TestCase):
    def test_a_better_split_loses_when_the_walk_is_long(self) -> None:
        # 30 cells still possible. Staying put leaves an uneven 20 and 9.
        # Walking 10 steps leaves a near split, 14 and 15. The even split
        # deletes more uncertainty and still loses, because the walk is paid
        # whether or not the detection helps.
        stay = type_a_score(20, 9, 30, distance=0, move_cost=1.0)
        hike = type_a_score(14, 15, 30, distance=10, move_cost=1.0)
        self.assertLess(stay, hike)
        # Same walk: the more balanced result is the cheaper one.
        uneven = type_a_score(20, 9, 30, distance=0, move_cost=1.0)
        even = type_a_score(14, 15, 30, distance=0, move_cost=1.0)
        self.assertLess(even, uneven)
        # Same split and the same walk. The leftover that sits farther away
        # costs more, even though both results leave the same number of cells.
        near = type_a_score(14, 15, 30, distance=0, move_cost=1.0, expected_distance=2)
        far = type_a_score(14, 15, 30, distance=0, move_cost=1.0, expected_distance=20)
        self.assertLess(near, far)
        self.assertAlmostEqual(far - near, 18.0)

    def test_type_b_prices_a_ping_and_a_silence_differently(self) -> None:
        ship_map, a, b, c = _line_map()
        alpha = math.log(2.0)
        belief = uniform_belief(3)
        graph = ship_map.graph.astype(np.float64)
        likelihood = np.exp(-alpha * (ship_map.euclid - 1.0))
        np.fill_diagonal(likelihood, 0.0)
        ping_mass, ping_future = _belief_branch(likelihood * belief, graph, 1.0)
        silent_likelihood = 1.0 - likelihood
        np.fill_diagonal(silent_likelihood, 0.0)
        silent_mass, silent_future = _belief_branch(
            silent_likelihood * belief, graph, 1.0
        )

        # Sense at a. b always pings (distance 1). c pings with probability 1/2.
        # P(ping) = (1/3)*1 + (1/3)*(1/2) = 1/2. Silence is only c, with mass 1/6.
        self.assertAlmostEqual(float(ping_mass[a]), 0.5)
        self.assertAlmostEqual(float(silent_mass[a]), 1.0 / 6.0)

        ping = update_type_b(belief, a, ship_map.euclid[a], alpha, "ping")
        silent = update_type_b(belief, a, ship_map.euclid[a], alpha, "silent")
        self.assertAlmostEqual(
            float(ping_future[a]),
            future_search_cost(ping, graph[a], 1.0),
        )
        self.assertAlmostEqual(
            float(silent_future[a]),
            future_search_cost(silent, graph[a], 1.0),
        )
        # Silence leaves the bot at c, two steps from a, so that branch is a
        # walk of 2. A ping leaves probability on b and c, which is cheaper.
        self.assertAlmostEqual(float(silent_future[a]), 2.0)
        self.assertLess(float(ping_future[a]), float(silent_future[a]))

        peak = 2.0 / 3.0
        expected_distance = peak * 1.0 + (1.0 / 3.0) * 2.0
        n_eff = 1.0 / (peak ** 2 + (1.0 / 3.0) ** 2)
        walk = peak * expected_distance + (1.0 - peak) * 1.0
        self.assertAlmostEqual(
            float(ping_future[a]),
            walk + 0.5 * math.log2(n_eff),
        )

    def test_small_k_matches_the_baseline_path(self) -> None:
        ship = generate_ship(12, random.Random(11))
        ship_map = ShipMap(ship)
        rng_a = random.Random(3)
        rng_b = random.Random(3)
        baseline = run_baseline_a(ship_map, 1, 4, 2, 1.0, rng_a)
        ours = run_expected_a(ship_map, 1, 4, 2, 1.0, rng_b)
        self.assertEqual(baseline, ours)
        free_base = run_baseline_a(ship_map, 1, 4, 1, 0.0, random.Random(3))
        free_ours = run_expected_a(ship_map, 1, 4, 1, 0.0, random.Random(3))
        self.assertEqual(free_base, free_ours)
        free_b_base = run_baseline_b(
            ship_map, 1, 4, 0.2, 0.0, random.Random(5), random.Random(6)
        )
        free_b_ours = run_expected_b(
            ship_map, 1, 4, 0.2, 0.0, random.Random(6), random.Random(5)
        )
        self.assertEqual(free_b_base, free_b_ours)

    def test_k0_on_a_line_detects_where_it_is_standing(self) -> None:
        cells = {(0, column) for column in range(6)}
        ship_map = ShipMap(Ship(6, frozenset(cells), 0, 0))
        possible = set(range(6))
        choice = choose_type_a(
            ship_map, possible, position=0, radius=0, move_cost=1.0, rng=random.Random(0)
        )
        self.assertEqual(choice, 0)
        possible.remove(0)
        choice = choose_type_a(
            ship_map, possible, position=0, radius=0, move_cost=1.0, rng=random.Random(0)
        )
        self.assertEqual(choice, 1)
        self.assertIn(choice, possible)

    def test_type_b_will_not_detect_in_a_cell_that_has_no_probability(self) -> None:
        ship_map, a, _b, c = _line_map()
        belief = np.zeros(3)
        belief[c] = 1.0
        alpha = 0.4
        likelihood = np.exp(-alpha * (ship_map.euclid - 1.0))
        np.fill_diagonal(likelihood, 0.0)
        choice = choose_type_b(
            ship_map, belief, position=a, alpha=alpha, move_cost=1.0, likelihood=likelihood
        )
        self.assertEqual(choice, c)

    def test_baseline_finds_immediately_when_it_starts_on_the_bot(self) -> None:
        ship = generate_ship(12, random.Random(5))
        ship_map = ShipMap(ship)
        cell = 3
        for result in (
            run_baseline_a(ship_map, cell, cell, 2, 1.0, random.Random(0)),
            run_baseline_b(
                ship_map, cell, cell, 1.5, 1.0, random.Random(0), random.Random(1)
            ),
        ):
            self.assertTrue(result.found)
            self.assertEqual(result.moves, 0)
            self.assertEqual(result.detects, 1)
            self.assertAlmostEqual(result.cost, 0.5)

    def test_expected_policies_still_find_a_bot_they_started_on(self) -> None:
        # We do not know the start cell is the bot, so a large square may walk
        # somewhere else before the first detection. k = 0 has no better square
        # to walk to, and a belief that is already certain detects there.
        ship = generate_ship(12, random.Random(5))
        ship_map = ShipMap(ship)
        cell = 3
        stay = run_expected_a(ship_map, cell, cell, 0, 1.0, random.Random(0))
        self.assertTrue(stay.found)
        self.assertEqual(stay.moves, 0)
        self.assertEqual(stay.detects, 1)

        wide = run_expected_a(ship_map, cell, cell, 6, 1.0, random.Random(0))
        self.assertTrue(wide.found)
        self.assertAlmostEqual(wide.cost, wide.moves + 0.5 * wide.detects)

        certain = np.zeros(len(ship_map.cells))
        certain[cell] = 1.0
        alpha = 0.4
        likelihood = np.exp(-alpha * (ship_map.euclid - 1.0))
        np.fill_diagonal(likelihood, 0.0)
        self.assertEqual(
            choose_type_b(
                ship_map, certain, cell, alpha, 1.0, likelihood
            ),
            cell,
        )

    def test_one_open_cell_is_found_immediately(self) -> None:
        ship_map = ShipMap(Ship(1, frozenset({(0, 0)}), 0, 0))
        result = run_expected_a(ship_map, 0, 0, 0, 1.0, random.Random(0))
        self.assertTrue(result.found)
        self.assertEqual(result.moves, 0)
        self.assertEqual(result.detects, 1)
        free = run_expected_b(ship_map, 0, 0, 0.2, 0.0, random.Random(0))
        self.assertTrue(free.found)
        self.assertAlmostEqual(free.cost, 0.5)

    def test_a_huge_radius_and_a_tiny_alpha_still_finish(self) -> None:
        ship = generate_ship(10, random.Random(9))
        ship_map = ShipMap(ship)
        lost = len(ship_map.cells) - 1
        wide = run_expected_a(ship_map, 0, lost, 100, 1.0, random.Random(2))
        soft = run_expected_b(ship_map, 0, lost, 0.0, 1.0, random.Random(3))
        self.assertTrue(wide.found)
        self.assertTrue(soft.found)
        self.assertLess(wide.detects, len(ship_map.cells) * 2)

    def test_ping_probability_at_the_ends_of_alpha(self) -> None:
        self.assertAlmostEqual(ping_probability(0.0, 8.0), 1.0)
        self.assertLess(ping_probability(6.0, 4.0), 1e-6)
        self.assertAlmostEqual(ping_probability(1.0, 1.0), 1.0)

    def test_a_miss_cannot_leave_the_bot_on_the_sensor_cell(self) -> None:
        ship_map, a, b, _c = _line_map()
        belief = uniform_belief(3)
        ping = update_type_b(belief, a, ship_map.euclid[a], 0.2, "ping")
        silent = update_type_b(belief, a, ship_map.euclid[a], 0.2, "silent")
        self.assertEqual(ping[a], 0.0)
        self.assertEqual(silent[a], 0.0)
        self.assertAlmostEqual(float(ping.sum()), 1.0)
        self.assertAlmostEqual(float(silent.sum()), 1.0)

    def test_an_impossible_update_raises(self) -> None:
        ship_map, a, _b, _c = _line_map()
        belief = np.zeros(3)
        belief[a] = 1.0
        with self.assertRaises(RuntimeError):
            update_type_b(belief, a, ship_map.euclid[a], 0.4, "silent")

    def test_disconnected_open_cells_are_rejected(self) -> None:
        ship = Ship(3, frozenset({(0, 0), (2, 2)}), 0, 0)
        with self.assertRaises(RuntimeError):
            ShipMap(ship)

    def test_radius_zero_does_not_count_a_neighbor_as_found(self) -> None:
        from lost_bot.search import observe_type_a

        self.assertEqual(observe_type_a((0, 0), (0, 1), 0), "silent")
        self.assertEqual(observe_type_a((0, 0), (0, 0), 0), "found")
        self.assertEqual(observe_type_a((0, 0), (1, 1), 1), "ping")

    def test_free_movement_type_b_charges_detections_only(self) -> None:
        ship = generate_ship(12, random.Random(6))
        ship_map = ShipMap(ship)
        result = run_expected_b(
            ship_map, 0, 4, 0.3, 0.0, random.Random(1), random.Random(2)
        )
        self.assertTrue(result.found)
        self.assertAlmostEqual(result.cost, 0.5 * result.detects)
        self.assertGreater(result.moves, 0)


if __name__ == "__main__":
    unittest.main()
