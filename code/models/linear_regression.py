###
# Regressió lineal múltiple amb descens del gradient
# Prediu l'índex de gravetat d'un accident.
#   1. Cap de setmana (0 o 1).
#   2. Nombre de vehicles implicats.
#   3. Hora i dia de la setmana (experiment).
#   4. Districte, barri o coordenades (experiment).
###

from time import perf_counter

import numpy as np


def train_model(X_train, y_train, alpha=0.1, max_iterations=1000):
    w = np.zeros(X_train.shape[1])
    m = len(X_train)

    for _ in range(max_iterations):
        errors = X_train @ w - y_train
        gradient = X_train.T @ errors / m
        w = w - alpha * gradient
    return w


def evaluate(model, X_test, y_test):
    pred = X_test @ model
    mae = np.abs(pred - y_test).mean()

    print("Pesos:", model)
    print(f"MAE regressió: {mae:.4f}")


def linear_regression_run(train, test, *, alpha=0.1, max_iterations=1000):
    """Entrena i avalua la regressió lineal amb terme independent."""
    started = perf_counter()
    train = np.asarray(train, dtype=float)
    test = np.asarray(test, dtype=float)
    if train.ndim != 2 or test.ndim != 2 or train.shape[1] != test.shape[1]:
        raise ValueError("Train and test must have the same columns in the same order.")
    if not len(train) or not len(test) or train.shape[1] < 2:
        raise ValueError("Train and test must contain rows, features and a target.")
    if not np.isfinite(train).all() or not np.isfinite(test).all():
        raise ValueError("Features and targets must contain finite numerical values.")

    if not np.isfinite(alpha) or alpha <= 0 or max_iterations < 1:
        raise ValueError("alpha must be finite and positive, and max_iterations must be positive.")

    X_train = np.column_stack((np.ones(len(train)), train[:, :-1]))
    X_test = np.column_stack((np.ones(len(test)), test[:, :-1]))
    y_train, y_test = train[:, -1], test[:, -1]
    try:
        with np.errstate(over="raise", invalid="raise"):
            model = train_model(X_train, y_train, alpha=alpha, max_iterations=max_iterations)
            errors = X_test @ model - y_test
            mae = float(np.abs(errors).mean())
            rmse = float(np.sqrt(np.mean(errors**2)))
            baseline_mae = float(np.abs(y_test - np.median(y_train)).mean())
    except FloatingPointError as exc:
        raise FloatingPointError("Gradient descent overflowed. Try a smaller alpha.") from exc
    return {
        "mae": mae,
        "rmse": rmse,
        "baseline_mae": baseline_mae,
        "elapsed_seconds": perf_counter() - started,
        "weights": model,
    }


if __name__ == "__main__":
    if __package__:
        from .dataload import load_data
    else:
        from dataload import load_data

    results = linear_regression_run(load_data(2010), load_data(2011))
    print("Pesos:", results["weights"])
    print(f"MAE: {results['mae']:.4f}")
    print(f"RMSE: {results['rmse']:.4f}")
    print(f"MAE (mediana d'entrenament): {results['baseline_mae']:.4f}")
    print(f"Temps d'execució: {results['elapsed_seconds']:.4f} s")
