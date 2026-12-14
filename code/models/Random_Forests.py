###
# Bosc aleatori de regressió
# Prediu l'índex de gravetat d'un accident.
#   1. Cap de setmana (0 o 1).
#   2. Nombre de vehicles implicats.
#   3. Hora i dia de la setmana (experiment).
#   4. Districte, barri o coordenades (experiment).
###

from time import perf_counter

import numpy as np


def best_split(data, features, min_leaf):
    columns, result = data[:, :-1], data[:, -1]
    n = len(result)
    total_squares = np.sum(result**2)
    best, best_error = None, np.inf

    for feature in features:
        order = np.argsort(columns[:, feature], kind="stable")
        values = columns[order, feature]
        cuts = np.flatnonzero(values[1:] > values[:-1]) + 1
        cuts = cuts[(cuts >= min_leaf) & (n - cuts >= min_leaf)]
        if not len(cuts):
            continue

        # Cada tall separa les primeres files ordenades de la resta.
        sums = np.cumsum(result[order])
        left_sums = sums[cuts - 1]
        right_sums = sums[-1] - left_sums
        errors = total_squares - left_sums**2 / cuts - right_sums**2 / (n - cuts)
        candidate = np.argmin(errors)
        if errors[candidate] < best_error:
            best = (feature, values[cuts[candidate] - 1])
            best_error = errors[candidate]

    return best


def build_tree(data, rng, max_depth=6, min_leaf=20, max_features=1, depth=0):
    result = data[:, -1]
    if depth == max_depth or len(result) < 2 * min_leaf or result.std() == 0:
        return result.mean()
    features = rng.choice(data.shape[1] - 1, size=max_features, replace=False)
    split = best_split(data, features, min_leaf)
    if split is None:
        return result.mean()
    f, t = split
    left = data[:, f] <= t
    right = data[:, f] > t
    return (f, t,
            build_tree(data[left], rng, max_depth, min_leaf, max_features, depth + 1),
            build_tree(data[right], rng, max_depth, min_leaf, max_features, depth + 1))


def train_rf(data, n_trees=100, seed=0, *, max_depth=6, min_leaf=20, max_features=1):
    rng = np.random.default_rng(seed)
    trees = []
    for _ in range(n_trees):
        idx = rng.integers(0, len(data), size=len(data))
        tree = build_tree(data[idx], rng, max_depth, min_leaf, max_features)
        trees.append(tree)
    return trees


def predict_tree(tree, instance):
    node = tree
    while type(node) == tuple:
        f, t, left, right = node
        if instance[f] <= t:
            node = left
        else:
            node = right
    return node


def predict_rf(trees, instance):
    total = 0
    for tree in trees:
        total += predict_tree(tree, instance)
    return total / len(trees)


def evaluate(trees, test):
    predictions = np.array([predict_rf(trees, row) for row in test[:, :-1]])
    return np.abs(predictions - test[:, -1]).mean()


def random_forest_run(
    train, test, *, n_trees=100, seed=0, max_depth=6, min_leaf=20, max_features=1
):
    """Entrena i avalua un bosc aleatori de regressió."""
    started = perf_counter()
    train = np.asarray(train, dtype=float)
    test = np.asarray(test, dtype=float)
    if train.ndim != 2 or test.ndim != 2 or train.shape[1] != test.shape[1]:
        raise ValueError("Train and test must have the same columns in the same order.")
    if not len(train) or not len(test) or train.shape[1] < 2:
        raise ValueError("Train and test must contain rows, features and a target.")
    if not np.isfinite(train).all() or not np.isfinite(test).all():
        raise ValueError("Features and targets must contain finite numerical values.")

    if n_trees < 1 or max_depth < 0 or min_leaf < 1:
        raise ValueError("n_trees and min_leaf must be positive, and max_depth must be nonnegative.")
    if not 1 <= max_features < train.shape[1]:
        raise ValueError("max_features must be between 1 and the number of input features.")
    trees = train_rf(
        train, n_trees=n_trees, seed=seed, max_depth=max_depth,
        min_leaf=min_leaf, max_features=max_features,
    )
    predictions = np.array([predict_rf(trees, row) for row in test[:, :-1]])
    errors = predictions - test[:, -1]
    return {
        "mae": float(np.abs(errors).mean()),
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "baseline_mae": float(np.abs(test[:, -1] - np.median(train[:, -1])).mean()),
        "elapsed_seconds": perf_counter() - started,
    }


if __name__ == "__main__":
    if __package__:
        from .dataload import load_data
    else:
        from dataload import load_data

    results = random_forest_run(load_data(2010), load_data(2011))
    print(f"MAE: {results['mae']:.4f}")
    print(f"RMSE: {results['rmse']:.4f}")
    print(f"MAE (mediana d'entrenament): {results['baseline_mae']:.4f}")
    print(f"Temps d'execució: {results['elapsed_seconds']:.4f} s")
