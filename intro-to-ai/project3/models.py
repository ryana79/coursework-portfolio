"""PCA, ridge regression, logistic regression, and a small neural net.

These are the fits used in the writeup. NumPy does the linear algebra. The
network is trained here rather than through a library so the update rule,
the penalty, and the early-stopping checkpoint are visible.

Scaling statistics and PCA are computed on the training ships only. Applying
them to the test ships is a separate call. The intercept is not penalized.
A constant column cannot be z-scored; it is dropped and the drop is returned
so the caller can say how many raster cells were walls in every frame.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def mean_interval(values: np.ndarray) -> tuple[float, float, float]:
    """Mean and normal 95% interval. A single value has a zero-width interval."""
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        raise ValueError("no values")
    mean = float(array.mean())
    if array.size < 2:
        return mean, mean, mean
    half = 1.96 * float(array.std(ddof=1) / np.sqrt(array.size))
    return mean, mean - half, mean + half


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    error = np.asarray(y_true, dtype=np.float64) - np.asarray(y_pred, dtype=np.float64)
    return float(np.sqrt(np.mean(error * error)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    error = np.asarray(y_true, dtype=np.float64) - np.asarray(y_pred, dtype=np.float64)
    return float(np.mean(np.abs(error)))


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    residual = y_true - np.asarray(y_pred, dtype=np.float64)
    total = y_true - float(y_true.mean())
    denominator = float(total @ total)
    if denominator <= 0.0:
        return 0.0
    return float(1.0 - (residual @ residual) / denominator)


@dataclass(frozen=True)
class Scaler:
    """Column z-score. Columns with std below `variance_floor` are removed."""

    mean: np.ndarray
    std: np.ndarray
    keep: np.ndarray

    def transform(self, features: np.ndarray) -> np.ndarray:
        scaled = (np.asarray(features, dtype=np.float64) - self.mean) / self.std
        return scaled[:, self.keep]


def fit_scaler(features: np.ndarray, variance_floor: float = 1e-8) -> Scaler:
    matrix = np.asarray(features, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] == 0:
        raise ValueError("scaler needs at least one row")
    mean = matrix.mean(axis=0)
    std = matrix.std(axis=0)
    keep = std >= variance_floor
    if not np.any(keep):
        raise ValueError("every column is constant")
    safe = std.copy()
    safe[~keep] = 1.0
    return Scaler(mean=mean, std=safe, keep=keep)


@dataclass(frozen=True)
class PCAModel:
    mean: np.ndarray
    components: np.ndarray
    explained: np.ndarray
    singular_values: np.ndarray

    def transform(self, features: np.ndarray) -> np.ndarray:
        centered = np.asarray(features, dtype=np.float64) - self.mean
        return centered @ self.components.T


def fit_pca(features: np.ndarray, components: int) -> PCAModel:
    """Economy SVD. `explained` sums to 1 over every component, not just the kept ones."""
    matrix = np.asarray(features, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] < 2:
        raise ValueError("PCA needs at least two rows")
    mean = matrix.mean(axis=0)
    _, singular, vt = np.linalg.svd(matrix - mean, full_matrices=False)
    energy = singular * singular
    total = float(energy.sum())
    explained = energy / total if total > 0.0 else np.zeros_like(energy)
    rank = max(1, min(components, vt.shape[0]))
    return PCAModel(
        mean=mean,
        components=vt[:rank],
        explained=explained,
        singular_values=singular,
    )


@dataclass(frozen=True)
class RidgeModel:
    intercept: float
    beta: np.ndarray

    def predict(self, features: np.ndarray) -> np.ndarray:
        return self.intercept + np.asarray(features, dtype=np.float64) @ self.beta


def fit_ridge(features: np.ndarray, target: np.ndarray, l2: float) -> RidgeModel:
    """Minimize mean squared error plus l2 * ||beta||^2. The intercept is free.

    `features` must already be centered. With that, the intercept is the mean
    of `target` and the penalty does not pull it. A positive `l2` is what the
    validation sweep chooses; the grid is extended if the best value sits on
    an endpoint.
    """
    if l2 < 0.0:
        raise ValueError("l2 must be non-negative")
    matrix = np.asarray(features, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    if matrix.ndim != 2 or len(matrix) != len(y) or len(y) == 0:
        raise ValueError("ridge received misaligned rows")
    intercept = float(y.mean())
    centered = y - intercept
    count, width = matrix.shape
    gram = (matrix.T @ matrix) / count + l2 * np.eye(width)
    rhs = (matrix.T @ centered) / count
    beta = np.linalg.solve(gram, rhs)
    return RidgeModel(intercept=intercept, beta=beta)


def extend_until_interior(
    grid: list[float],
    scores: list[float],
    score_fn,
    grow: str,
    limit: int = 3,
) -> tuple[list[float], list[float]]:
    """If the best score sits on an endpoint, grow the grid in that direction.

    `grow` is "geometric" for a positive penalty (multiply or divide by 10)
    or "double" for a hidden-layer width. Stops after `limit` extensions or
    when the best score is strictly inside the grid.
    """
    grid = list(grid)
    scores = list(scores)
    if len(grid) != len(scores) or len(grid) < 2:
        raise ValueError("grid and scores must be the same length, at least 2")
    for _ in range(limit):
        best = int(np.argmin(scores))
        if 0 < best < len(grid) - 1:
            return grid, scores
        if best == 0:
            new_value = _extend_down(grid[0], grow)
            if new_value is None or new_value in grid:
                return grid, scores
            grid.insert(0, new_value)
            scores.insert(0, float(score_fn(new_value)))
        else:
            new_value = _extend_up(grid[-1], grow)
            if new_value is None or new_value in grid:
                return grid, scores
            grid.append(new_value)
            scores.append(float(score_fn(new_value)))
    return grid, scores


def _extend_down(value: float, grow: str) -> float | None:
    if grow == "geometric":
        return value / 10.0
    if grow == "double":
        halved = int(value) // 2
        return float(halved) if halved >= 4 else None
    raise ValueError(grow)


def _extend_up(value: float, grow: str) -> float | None:
    if grow == "geometric":
        return value * 10.0
    if grow == "double":
        doubled = int(value) * 2
        return float(doubled) if doubled <= 256 else None
    raise ValueError(grow)


@dataclass(frozen=True)
class LogisticModel:
    weights: np.ndarray

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        matrix = np.asarray(features, dtype=np.float64)
        logits = np.clip(matrix @ self.weights[1:] + self.weights[0], -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-logits))

    def predict(self, features: np.ndarray) -> np.ndarray:
        return (self.predict_proba(features) >= 0.5).astype(np.int32)


def fit_logistic(
    features: np.ndarray,
    labels: np.ndarray,
    l2: float,
    max_iter: int = 40,
    tol: float = 1e-6,
) -> LogisticModel:
    """L2-regularized logistic regression by Newton / IRLS.

    The penalty applies to every weight except the intercept. A 1e-8 ridge on
    the Hessian keeps a separated dataset from producing an infinite step
    when `l2` itself is tiny.
    """
    if l2 < 0.0:
        raise ValueError("l2 must be non-negative")
    matrix = np.asarray(features, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if matrix.ndim != 2 or len(matrix) != len(y):
        raise ValueError("logistic received misaligned rows")
    count, width = matrix.shape
    design = np.column_stack([np.ones(count), matrix])
    weights = np.zeros(width + 1, dtype=np.float64)
    penalty = np.full(width + 1, l2)
    penalty[0] = 0.0
    for _ in range(max_iter):
        logits = np.clip(design @ weights, -30.0, 30.0)
        probability = 1.0 / (1.0 + np.exp(-logits))
        curvature = np.maximum(probability * (1.0 - probability), 1e-6)
        gradient = design.T @ (probability - y) / count + penalty * weights
        weighted = design * curvature[:, None]
        hessian = (design.T @ weighted) / count + np.diag(penalty + 1e-8)
        hessian[0, 0] -= 1e-8
        step = np.linalg.solve(hessian, gradient)
        weights = weights - step
        if float(np.max(np.abs(step))) < tol:
            break
    return LogisticModel(weights=weights)


@dataclass
class MLPModel:
    """One hidden layer, ReLU, linear output. Biases are not penalized."""

    w1: np.ndarray
    b1: np.ndarray
    w2: np.ndarray
    b2: float
    y_mean: float
    y_std: float

    def predict(self, features: np.ndarray) -> np.ndarray:
        hidden = np.maximum(np.asarray(features, dtype=np.float64) @ self.w1 + self.b1, 0.0)
        standardized = hidden @ self.w2 + self.b2
        return standardized * self.y_std + self.y_mean


def _mlp_grads(
    features: np.ndarray,
    target: np.ndarray,
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: float,
    l2: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    hidden_in = features @ w1 + b1
    active = hidden_in > 0.0
    hidden = np.where(active, hidden_in, 0.0)
    predicted = hidden @ w2 + b2
    delta = (predicted - target) / len(features)
    grad_w2 = hidden.T @ delta + l2 * w2
    grad_b2 = float(delta.sum())
    back = delta[:, None] * w2[None, :]
    back *= active
    grad_w1 = features.T @ back + l2 * w1
    grad_b1 = back.sum(axis=0)
    return grad_w1, grad_b1, grad_w2, grad_b2


def fit_mlp(
    features: np.ndarray,
    target: np.ndarray,
    features_val: np.ndarray,
    target_val: np.ndarray,
    hidden: int,
    l2: float,
    lr: float,
    seed: int,
    epochs: int = 400,
    patience: int = 30,
    batch: int = 64,
) -> MLPModel:
    """SGD on standardized targets. Restores the weights with the best validation RMSE."""
    if hidden < 1 or lr <= 0.0 or l2 < 0.0:
        raise ValueError("invalid MLP hyperparameters")
    matrix = np.asarray(features, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    y_mean = float(y.mean())
    y_std = float(y.std())
    if y_std < 1e-8:
        y_std = 1.0
    y_train = (y - y_mean) / y_std
    rng = np.random.default_rng(seed)
    width = matrix.shape[1]
    w1 = rng.normal(0.0, np.sqrt(2.0 / width), size=(width, hidden))
    b1 = np.zeros(hidden)
    w2 = rng.normal(0.0, np.sqrt(1.0 / hidden), size=hidden)
    b2 = 0.0
    best = (w1.copy(), b1.copy(), w2.copy(), b2)
    best_score = math_inf()
    waited = 0
    count = len(matrix)
    for _ in range(epochs):
        order = rng.permutation(count)
        for start in range(0, count, batch):
            batch_index = order[start : start + batch]
            grads = _clip_grads(
                _mlp_grads(
                    matrix[batch_index],
                    y_train[batch_index],
                    w1,
                    b1,
                    w2,
                    b2,
                    l2,
                )
            )
            w1 -= lr * grads[0]
            b1 -= lr * grads[1]
            w2 -= lr * grads[2]
            b2 -= lr * grads[3]
        model = MLPModel(w1, b1, w2, b2, y_mean, y_std)
        score = rmse(target_val, model.predict(features_val))
        if score < best_score - 1e-4:
            best_score = score
            best = (w1.copy(), b1.copy(), w2.copy(), float(b2))
            waited = 0
        else:
            waited += 1
            if waited >= patience:
                break
    return MLPModel(best[0], best[1], best[2], best[3], y_mean, y_std)


def _clip_grads(grads, max_norm: float = 5.0):
    """Keep a too-large learning rate from blowing up a sweep entry."""
    squares = float(np.sum(grads[0] * grads[0]))
    squares += float(np.sum(grads[1] * grads[1]))
    squares += float(np.sum(grads[2] * grads[2]))
    squares += float(grads[3]) ** 2
    norm = squares ** 0.5
    if norm <= max_norm or norm == 0.0:
        return grads
    scale = max_norm / norm
    return grads[0] * scale, grads[1] * scale, grads[2] * scale, grads[3] * scale


def math_inf() -> float:
    return float("inf")


def split_ships(
    n_ships: int,
    n_train: int,
    n_val: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Partition ship ids. Every placement on a ship stays in one part."""
    if n_train < 1 or n_val < 1 or n_train + n_val >= n_ships:
        raise ValueError("split leaves no ship for train, validation, or test")
    permutation = np.random.default_rng(seed).permutation(n_ships)
    train = np.sort(permutation[:n_train])
    val = np.sort(permutation[n_train : n_train + n_val])
    test = np.sort(permutation[n_train + n_val :])
    return train, val, test


def clustered_rate(
    correct: np.ndarray,
    groups: np.ndarray,
    n_boot: int = 2000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Accuracy and a percentile interval from resampling whole groups.

    Frames that share a ship are not independent. The interval resamples
    ships, then recomputes accuracy, which is the uncertainty that matches
    the split.
    """
    correct = np.asarray(correct, dtype=np.float64)
    groups = np.asarray(groups)
    if len(correct) != len(groups) or len(correct) == 0:
        raise ValueError("clustered_rate received empty or misaligned rows")
    point = float(correct.mean())
    unique = np.unique(groups)
    buckets = [correct[groups == group] for group in unique]
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot, dtype=np.float64)
    for draw in range(n_boot):
        chosen = rng.integers(0, len(buckets), size=len(buckets))
        total = 0.0
        count = 0
        for index in chosen:
            total += float(buckets[index].sum())
            count += int(buckets[index].size)
        draws[draw] = total / count
    low, high = np.percentile(draws, [2.5, 97.5])
    return point, float(low), float(high)
