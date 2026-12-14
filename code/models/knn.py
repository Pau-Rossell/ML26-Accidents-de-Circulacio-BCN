###
# Regressió amb KNN
# Prediu l'índex de gravetat d'un accident.
#   1. Cap de setmana (0 o 1).
#   2. Nombre de vehicles implicats.
#   3. Hora i dia de la setmana (experiment).
#   4. Districte, barri o coordenades (experiment).
###

from time import perf_counter

import numpy as np


def distance(instancia1: np.ndarray, instancia2: np.ndarray) -> np.float64:
    dist = np.linalg.norm(instancia1 - instancia2)
    return dist


def most_common(arr):
    values, counts = np.unique(arr, return_counts=True)
    return values[counts.argmax()]


def train_knn(instance: np.ndarray, data: np.ndarray) -> np.ndarray:
    return np.linalg.norm(data - instance, axis=1)


def predict_knn(data: np.ndarray, distances: np.ndarray, k: int = 5):
    prediction_idx = np.argsort(distances, kind="stable")[:k]
    neighbor_labels = data[prediction_idx, -1]
    return neighbor_labels.mean()


def predict(train: np.ndarray, instances: np.ndarray, k: int = 5) -> np.ndarray:
    train_features = train[:, :-1]
    predictions = np.empty(len(instances))
    for i, instance in enumerate(instances):
        distances = train_knn(instance, train_features)
        predictions[i] = predict_knn(train, distances, k)
    return predictions


def evaluate(train: np.ndarray, test: np.ndarray, k: int = 5) -> float:
    """Retorna el MAE. L'etiqueta és a l'última columna."""
    return np.abs(predict(train, test[:, :-1], k) - test[:, -1]).mean()


def knn_run(train, test, *, k=5):
    """Avalua el KNN amb les variables numèriques proporcionades."""
    started = perf_counter()
    train = np.asarray(train, dtype=float)
    test = np.asarray(test, dtype=float)
    #Comprovacions:
    if train.ndim != 2 or test.ndim != 2 or train.shape[1] != test.shape[1]:
        raise ValueError("Train and test must have the same columns in the same order.")
    if not len(train) or not len(test) or train.shape[1] < 2:
        raise ValueError("Train and test must contain rows, features and a target.")
    if not np.isfinite(train).all() or not np.isfinite(test).all():
        raise ValueError("Features and targets must contain finite numerical values.")

    if not 1 <= k <= len(train):
        raise ValueError("k must be between 1 and the number of training rows.")
    predictions = predict(train, test[:, :-1], k)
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

    results = knn_run(load_data(2010), load_data(2011), k=25)
    print(f"MAE: {results['mae']:.4f}")
    print(f"RMSE: {results['rmse']:.4f}")
    print(f"MAE (mediana d'entrenament): {results['baseline_mae']:.4f}")
    print(f"Temps d'execució: {results['elapsed_seconds']:.4f} s")
