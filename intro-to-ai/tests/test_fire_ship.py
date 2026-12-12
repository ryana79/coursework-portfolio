"""Correctness tests for the fire-ship simulator."""

from __future__ import annotations

import csv
from pathlib import Path
import random
import tempfile
import unittest

from analyze_decisions import exact_mcnemar_p, load_results
from design_ship import is_connected, propose_swap, winnable_buttons
from fire_ship.bots import (
    _estimated_burn_probability,
    choose_dynamic_step,
    risk_aware_path,
)
from fire_ship.core import (
    Scenario,
    Ship,
    advance_fire,
    generate_ship,
    guaranteed_win_path,
    multi_source_distances,
    path_beats_any_fire,
    run_simulation,
    sample_scenario,
    shortest_path,
)
from fire_ship.experiment import run_experiment, summarize


def make_ship(dimension: int, cells: set[tuple[int, int]]) -> Ship:
    return Ship(
        dimension=dimension,
        open_cells=frozenset(cells),
        initial_dead_ends=0,
        final_dead_ends=0,
    )


class ShipGenerationTests(unittest.TestCase):
    def test_generated_ship_is_connected_and_reduces_dead_ends(self) -> None:
        ship = generate_ship(30, random.Random(440))
        distances = multi_source_distances(ship, [next(iter(ship.open_cells))])

        self.assertEqual(set(distances), set(ship.open_cells))
        self.assertGreater(len(ship.open_cells), 30)
        self.assertLessEqual(
            ship.final_dead_ends,
            ship.initial_dead_ends // 2,
        )

    def test_generation_is_reproducible(self) -> None:
        first = generate_ship(20, random.Random(7))
        second = generate_ship(20, random.Random(7))
        self.assertEqual(first, second)

    def test_scenario_uses_three_distinct_open_cells(self) -> None:
        ship = generate_ship(20, random.Random(12))
        scenario = sample_scenario(ship, random.Random(13))

        positions = {scenario.bot, scenario.button, scenario.fire}
        self.assertEqual(len(positions), 3)
        self.assertTrue(positions <= ship.open_cells)


class PathAndFireTests(unittest.TestCase):
    def setUp(self) -> None:
        self.ship = make_ship(
            3,
            {
                (0, 0),
                (0, 1),
                (0, 2),
                (1, 0),
                (1, 1),
                (1, 2),
            },
        )

    def test_shortest_path_avoids_blocked_cells(self) -> None:
        path = shortest_path(
            self.ship,
            (0, 0),
            (0, 2),
            blocked={(0, 1)},
        )
        self.assertEqual(path, [(0, 0), (1, 0), (1, 1), (1, 2), (0, 2)])

    def test_fire_update_is_simultaneous(self) -> None:
        line = make_ship(3, {(1, 0), (1, 1), (1, 2)})
        burning = advance_fire(
            line,
            {(1, 0)},
            flammability=1.0,
            rng=random.Random(1),
        )
        self.assertEqual(burning, {(1, 0), (1, 1)})

    def test_zero_flammability_does_not_spread(self) -> None:
        burning = advance_fire(
            self.ship,
            {(0, 0)},
            flammability=0.0,
            rng=random.Random(1),
        )
        self.assertEqual(burning, {(0, 0)})

    def test_fire_probability_uses_all_burning_neighbors(self) -> None:
        class FixedRandom(random.Random):
            def __init__(self, value: float) -> None:
                self.value = value

            def random(self) -> float:
                return self.value

        line = make_ship(3, {(1, 0), (1, 1), (1, 2)})
        burning = {(1, 0), (1, 2)}

        catches_fire = advance_fire(line, burning, 0.5, FixedRandom(0.74))
        stays_open = advance_fire(line, burning, 0.5, FixedRandom(0.76))

        # With K=2 and q=0.5, the ignition probability is 1-(1-.5)^2=.75.
        self.assertIn((1, 1), catches_fire)
        self.assertNotIn((1, 1), stays_open)

    def test_dynamic_bots_use_their_expected_routes(self) -> None:
        ship = make_ship(
            4,
            {
                (0, 0),
                (0, 1),
                (0, 2),
                (0, 3),
                (1, 0),
                (1, 1),
                (1, 2),
                (1, 3),
                (2, 0),
                (2, 1),
                (2, 2),
                (2, 3),
            },
        )
        start = (1, 0)
        button = (1, 3)
        burning = {(0, 2)}

        bot_two_step = choose_dynamic_step(2, ship, start, button, burning)
        bot_three_step = choose_dynamic_step(3, ship, start, button, burning)

        self.assertEqual(bot_two_step, (1, 1))
        self.assertEqual(bot_three_step, (2, 0))

    def test_risk_aware_path_never_uses_current_fire(self) -> None:
        path = risk_aware_path(
            self.ship,
            (0, 0),
            (0, 2),
            burning={(0, 1)},
            flammability=0.4,
        )
        self.assertIsNotNone(path)
        self.assertNotIn((0, 1), path)

    def test_risk_aware_path_matches_brute_force_on_every_small_grid_case(
        self,
    ) -> None:
        """Check the search against exhaustive enumeration on a 3 by 3 ship.

        Every extra step raises both the move count and the chance the fire has
        arrived, so a lowest-cost route never revisits a cell and enumerating
        the simple paths is enough. All 9 * 8 * 7 placements of the bot, button,
        and fire are tried at four flammabilities, for 2,016 cases.
        """
        ship = make_ship(
            3,
            {(row, column) for row in range(3) for column in range(3)},
        )
        cells = sorted(ship.open_cells)
        checked = 0

        for q in (0.15, 0.35, 0.6, 0.9):
            for start in cells:
                for button in cells:
                    if button == start:
                        continue
                    for fire in cells:
                        if fire in {start, button}:
                            continue

                        burning = {fire}
                        distances = multi_source_distances(ship, burning)

                        def score(path: list[tuple[int, int]]) -> float:
                            total = 0.0
                            for arrival, cell in enumerate(path[1:], start=1):
                                probability = _estimated_burn_probability(
                                    distances[cell],
                                    arrival,
                                    q,
                                )
                                total += (
                                    1.0
                                    + 8.0 * probability / (1.05 - probability)
                                )
                            return total

                        possible: list[list[tuple[int, int]]] = []

                        def collect(
                            current: tuple[int, int],
                            path: list[tuple[int, int]],
                        ) -> None:
                            if current == button:
                                possible.append(path)
                                return
                            for neighbor in ship.neighbors(current):
                                if neighbor in burning or neighbor in path:
                                    continue
                                collect(neighbor, path + [neighbor])

                        collect(start, [start])
                        chosen = risk_aware_path(ship, start, button, burning, q)
                        checked += 1

                        if not possible:
                            self.assertIsNone(chosen)
                            continue
                        self.assertIsNotNone(chosen)
                        self.assertNotIn(fire, chosen)
                        self.assertAlmostEqual(
                            score(chosen),
                            min(score(path) for path in possible),
                        )

        self.assertEqual(checked, 2016)


class SimulationTests(unittest.TestCase):
    def test_bot_reaches_button_when_fire_cannot_spread(self) -> None:
        ship = make_ship(
            3,
            {
                (0, 0),
                (0, 1),
                (0, 2),
                (1, 0),
                (1, 1),
                (1, 2),
            },
        )
        scenario = Scenario(
            ship=ship,
            bot=(1, 0),
            button=(1, 2),
            fire=(0, 2),
        )
        for bot in range(1, 5):
            with self.subTest(bot=bot):
                result = run_simulation(scenario, bot, 0.0, fire_seed=9)
                self.assertTrue(result.success)
                self.assertEqual(result.steps, 2)

    def test_bot_one_ignores_future_spread(self) -> None:
        ship = make_ship(
            3,
            {(0, 1), (1, 0), (1, 1), (1, 2)},
        )
        scenario = Scenario(
            ship=ship,
            bot=(1, 0),
            button=(1, 2),
            fire=(0, 1),
        )
        result = run_simulation(scenario, 1, 1.0, fire_seed=1)
        self.assertFalse(result.success)
        self.assertEqual(result.outcome, "burned")
        self.assertEqual(result.steps, 1)

    def test_reaching_button_happens_before_fire_spreads(self) -> None:
        ship = make_ship(3, {(1, 0), (1, 1), (0, 1)})
        scenario = Scenario(
            ship=ship,
            bot=(1, 0),
            button=(1, 1),
            fire=(0, 1),
        )

        result = run_simulation(scenario, 2, 1.0, fire_seed=1)

        self.assertTrue(result.success)
        self.assertEqual(result.steps, 1)


class GuaranteedWinTests(unittest.TestCase):
    """The proof must never promise a win the simulator does not deliver."""

    def scenarios(self, count: int, dimension: int = 12):
        for index in range(count):
            rng = random.Random(900 + index)
            ship = generate_ship(dimension, rng)
            yield sample_scenario(ship, rng)

    def test_promised_route_survives_the_fastest_possible_fire(self) -> None:
        proved = 0
        for scenario in self.scenarios(40):
            path = guaranteed_win_path(
                scenario.ship,
                scenario.bot,
                scenario.button,
                scenario.fire,
            )
            if path is None:
                continue
            proved += 1

            # q=1 ignites every neighbor each turn, the worst case the proof
            # claims to withstand, so replay the route against it directly.
            burning = {scenario.fire}
            rng = random.Random(0)
            for step, cell in enumerate(path[1:], start=1):
                self.assertNotIn(cell, burning)
                if cell == scenario.button:
                    break
                burning = advance_fire(scenario.ship, burning, 1.0, rng)
                self.assertNotIn(cell, burning)
            self.assertEqual(path[-1], scenario.button)

        self.assertGreater(proved, 0)

    def test_winning_at_q_one_implies_the_configuration_was_provable(self) -> None:
        for scenario in self.scenarios(40):
            provable = (
                guaranteed_win_path(
                    scenario.ship,
                    scenario.bot,
                    scenario.button,
                    scenario.fire,
                )
                is not None
            )
            for bot in range(1, 5):
                result = run_simulation(scenario, bot, 1.0, fire_seed=5)
                if result.success:
                    self.assertTrue(
                        provable,
                        f"bot {bot} won a run the proof called unwinnable",
                    )

    def test_proof_shortcut_agrees_with_the_full_rollout(self) -> None:
        for scenario in self.scenarios(25):
            for q in (0.2, 0.5, 1.0):
                for fire_seed in (1, 2):
                    rolled = run_simulation(scenario, 1, q, fire_seed=fire_seed)
                    proved = run_simulation(
                        scenario,
                        1,
                        q,
                        fire_seed=fire_seed,
                        prove_decided_runs=True,
                    )
                    self.assertEqual(rolled.success, proved.success)
                    self.assertEqual(rolled.steps, proved.steps)
                    if proved.resolved_by_proof:
                        self.assertEqual(proved.cells_burned, 1)

    def test_path_beats_any_fire_rejects_a_route_the_fire_cuts(self) -> None:
        line = make_ship(1, {(0, index) for index in range(5)})
        fire_distance = multi_source_distances(line, [(0, 4)])
        # Walking into a fire three cells away needs the fire to stay put.
        self.assertFalse(
            path_beats_any_fire(
                [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4)],
                fire_distance,
                button=(0, 4),
            )
        )

    def test_unreachable_fire_never_blocks_a_route(self) -> None:
        split = make_ship(3, {(0, 0), (0, 1), (2, 2)})
        path = guaranteed_win_path(split, (0, 0), (0, 1), (2, 2))
        self.assertEqual(path, [(0, 0), (0, 1)])

    def test_all_button_shortcut_matches_the_per_button_search(self) -> None:
        """The layout search settles every button with one BFS per (fire, bot).

        That shortcut is only worth having if it agrees exactly with the
        per-button proof search it replaces, so check it triple by triple.
        """
        checked = 0
        for seed in range(3):
            ship = generate_ship(6, random.Random(seed))
            cells = sorted(ship.open_cells)
            for fire in cells:
                for bot in cells:
                    if bot == fire:
                        continue
                    expected = sum(
                        guaranteed_win_path(ship, bot, button, fire) is not None
                        for button in cells
                        if button not in (fire, bot)
                    )
                    self.assertEqual(
                        winnable_buttons(ship, bot, fire),
                        expected,
                        msg=f"seed={seed} fire={fire} bot={bot}",
                    )
                    checked += 1
        self.assertGreater(checked, 1000)

    def test_designed_layout_keeps_its_cell_count_and_stays_connected(self) -> None:
        """The swap move is the only thing stopping the search from cheating.

        A layout with fewer open cells is trivially more survivable, so a swap
        that changed the count or split the ship would invalidate the result.
        """
        rng = random.Random(7)
        ship = generate_ship(10, random.Random(3))
        open_cells = set(ship.open_cells)
        for _ in range(25):
            proposal = propose_swap(open_cells, 10, rng)
            if proposal is None:
                continue
            self.assertEqual(len(proposal), len(open_cells))
            self.assertTrue(is_connected(proposal, 10))
            open_cells = proposal


class ExperimentTests(unittest.TestCase):
    def test_wilson_interval_has_uncertainty_at_extreme_rates(self) -> None:
        rows = [
            {
                "q": 0.0,
                "bot": 1,
                "success": 1,
                "steps": 5,
                "runtime_ms": 1.0,
            }
            for _ in range(100)
        ]

        summary = summarize(rows)[0]

        self.assertLess(summary["ci95_low"], 1.0)
        self.assertEqual(summary["ci95_high"], 1.0)

    def test_decision_analysis_preserves_q_order_from_results(self) -> None:
        contents = (
            "seed,dimension,q,trial,bot,success\n"
            "440,10,0.5,0,1,1\n"
            "440,10,0.1,0,1,1\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.csv"
            path.write_text(contents, encoding="utf-8")
            _, _, _, q_values, _ = load_results(path)

        self.assertEqual(q_values, [0.5, 0.1])

    def test_exact_mcnemar_values_match_known_counts(self) -> None:
        self.assertEqual(exact_mcnemar_p(0, 0), 1.0)
        self.assertEqual(exact_mcnemar_p(3, 0), 0.25)
        self.assertAlmostEqual(exact_mcnemar_p(15, 0), 0.00006103515625)

    def test_repeated_experiments_replace_the_worker_scenario_bank(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            first_output = Path(directory) / "first"
            second_output = Path(directory) / "second"
            first_raw, _ = run_experiment(
                dimension=8,
                trials=2,
                q_values=[0.5, 0.1],
                seed=10,
                output_directory=first_output,
            )
            second_raw, _ = run_experiment(
                dimension=9,
                trials=1,
                q_values=[0.2],
                seed=20,
                output_directory=second_output,
            )

            with first_raw.open(encoding="utf-8") as file:
                q_order = []
                for row in csv.DictReader(file):
                    q = float(row["q"])
                    if q not in q_order:
                        q_order.append(q)
            with second_raw.open(encoding="utf-8") as file:
                second_rows = list(csv.DictReader(file))

        self.assertEqual(q_order, [0.5, 0.1])
        self.assertTrue(second_rows)
        self.assertTrue(all(int(row["dimension"]) == 9 for row in second_rows))


if __name__ == "__main__":
    unittest.main()
