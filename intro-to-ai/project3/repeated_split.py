"""Ship-fold check that the step model beats guessing the training mean.

The primary split in analyze.py holds out one set of 12 ships. Those ships
can be systematically shorter or longer than the training ships, and one draw
is a noisy verdict. This rotates every ship through a test fold.

Run from the project directory after features.npz exists:

    python3 -m project3.repeated_split
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from project3.dataset import load_dataset
from project3.models import fit_mlp, fit_ridge, fit_scaler, mae, r2_score, rmse

L2_GRID = [1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0]


def main() -> None:
    root = Path("results_p3")
    dataset = load_dataset(root / "dataset.npz")
    features = np.load(root / "features.npz")["X"]
    ours = (dataset["frame_bot"] == 1) & (dataset["frame_remaining"] >= 0)
    target = dataset["frame_remaining"].astype(np.float64)
    ships = dataset["frame_ship"]
    folds = np.array_split(np.random.default_rng(0).permutation(72), 6)

    ridge_rows = []
    network_rows = []
    predictions = []
    actuals = []
    for fold in folds:
        test = np.isin(ships, fold) & ours
        rest = np.unique(ships[ours & ~test])
        val_ships, train_ships = rest[:12], rest[12:]
        train = np.isin(ships, train_ships) & ours
        val = np.isin(ships, val_ships) & ours
        scaler = fit_scaler(features[train])
        x_train = scaler.transform(features[train])
        x_val = scaler.transform(features[val])
        x_test = scaler.transform(features[test])
        y_train, y_val, y_test = target[train], target[val], target[test]

        best_l2, best_score = L2_GRID[0], float("inf")
        for penalty in L2_GRID:
            model = fit_ridge(x_train, y_train, penalty)
            score = rmse(y_val, model.predict(x_val))
            if score < best_score:
                best_l2, best_score = penalty, score
        ridge = fit_ridge(x_train, y_train, best_l2)
        ridge_pred = ridge.predict(x_test)
        network = fit_mlp(
            x_train,
            y_train,
            x_val,
            y_val,
            hidden=32,
            l2=0.1,
            lr=0.1,
            seed=0,
            epochs=400,
            patience=30,
        )
        network_pred = network.predict(x_test)
        guess = np.full(y_test.shape, float(y_train.mean()))
        ridge_rows.append(_row(y_test, ridge_pred, guess, best_l2))
        network_rows.append(_row(y_test, network_pred, guess, 0.1))
        predictions.append(ridge_pred)
        actuals.append(y_test)
        print(
            f"ridge {ridge_rows[-1]['rmse']:.1f} net {network_rows[-1]['rmse']:.1f} "
            f"guess {ridge_rows[-1]['null_rmse']:.1f}",
            flush=True,
        )

    predicted = np.concatenate(predictions)
    actual = np.concatenate(actuals)
    order = np.argsort(predicted)
    bins = []
    for chunk in np.array_split(order, 8):
        bins.append(
            {
                "predicted": float(predicted[chunk].mean()),
                "actual": float(actual[chunk].mean()),
                "n": int(len(chunk)),
            }
        )
    summary = {
        "ridge_folds": ridge_rows,
        "network_folds": network_rows,
        "ridge_pooled_rmse": rmse(actual, predicted),
        "ridge_pooled_mae": mae(actual, predicted),
        "ridge_pooled_r2": r2_score(actual, predicted),
        "calibration": bins,
    }
    (root / "repeated_split.json").write_text(json.dumps(summary, indent=2))
    _plots(actual, predicted, bins, root / "figures")
    print(f"wrote {root / 'repeated_split.json'}", flush=True)


def _row(y_true, y_pred, guess, penalty) -> dict:
    return {
        "l2": float(penalty),
        "rmse": rmse(y_true, y_pred),
        "null_rmse": rmse(y_true, guess),
        "r2": r2_score(y_true, y_pred),
        "r2_null": r2_score(y_true, guess),
    }


def _plots(actual, predicted, bins, figures: Path) -> None:
    figures.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(4.4, 4.2))
    axis.scatter(actual, predicted, s=6, alpha=0.15, color="#D07A2F")
    limit = max(float(np.percentile(actual, 99)), float(np.percentile(predicted, 99)))
    axis.plot([0, limit], [0, limit], color="#444444", linewidth=1)
    axis.set_xlim(0, limit)
    axis.set_ylim(0, limit)
    axis.set_xlabel("Steps remaining")
    axis.set_ylabel("Predicted, ship held out")
    fig.tight_layout()
    fig.savefig(figures / "pred_vs_actual_folds.png", dpi=140)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(4.4, 4.2))
    axis.plot(
        [row["predicted"] for row in bins],
        [row["actual"] for row in bins],
        marker="o",
        color="#4E5B4A",
    )
    hi = max(max(row["predicted"], row["actual"]) for row in bins)
    axis.plot([0, hi], [0, hi], color="#888888", linewidth=1)
    axis.set_xlabel("Mean prediction in bin")
    axis.set_ylabel("Mean steps remaining")
    fig.tight_layout()
    fig.savefig(figures / "calibration_folds.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
