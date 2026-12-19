"""Export a self-contained linear predictor using the original ship split."""
import json
import sys
from pathlib import Path

import numpy as np

from .features import FEATURE_NAMES
from .models import fit_ridge, fit_scaler, mae, rmse, split_ships


def export(root):
    x = np.load(root / "features.npz")["X"]
    dataset = np.load(root / "dataset.npz")
    y = dataset["frame_remaining"].astype(float)
    ours = (dataset["frame_bot"] == 1) & (y >= 0)
    train, val, test = [
        ours & np.isin(dataset["frame_ship"], ids)
        for ids in split_ships(72, 48, 12, 0)
    ]
    scaler = fit_scaler(x[train])
    features = scaler.transform(x)
    candidates = [fit_ridge(features[train], y[train], 10.0**p) for p in range(-7, 4)]
    model = min(candidates, key=lambda m: rmse(y[val], m.predict(features[val])))
    weights = np.zeros(x.shape[1])
    weights[scaler.keep] = model.beta / scaler.std[scaler.keep]
    bias = float(model.intercept - scaler.mean @ weights)
    raw = x[test] @ weights + bias
    np.testing.assert_allclose(raw, model.predict(features[test]), atol=1e-8)
    return dict(version="ship-ridge-1", features=FEATURE_NAMES,
                weights=weights.tolist(), bias=bias, example=x[test][0].tolist(),
                expected=max(0., raw[0]), frames=int(test.sum()),
                mae=mae(y[test], raw.clip(min=0)),
                baseline_mae=mae(y[test], np.full(test.sum(), y[train].mean())))


if __name__ == "__main__":
    print(json.dumps(export(Path(sys.argv[1])), indent=2, allow_nan=False))
