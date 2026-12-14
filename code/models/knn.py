import numpy as np


def distance(instancia1: np.ndarray, instancia2: np.ndarray) -> np.float64:
    dist = np.linalg.norm(instancia1 - instancia2)
    return dist


def most_common(arr):
    values, counts = np.unique(arr, return_counts=True)
    return values[counts.argmax()]


def train_knn(instance: np.ndarray, data: np.ndarray) -> np.ndarray:
    distances = np.empty(len(data), dtype=float)
    for idx, neighbor in enumerate(data):
        distances[idx] = distance(instance, neighbor)
    return distances


def predict_knn(data: np.ndarray, distances: np.ndarray, k: int = 5):
    prediction_idx = np.argsort(distances, kind="stable")[:k]
    neighbor_labels = data[prediction_idx, -1]
    return neighbor_labels.mean()


def evaluate(train: np.ndarray, test: np.ndarray, k: int = 5) -> float:
    """Retorna el MAE. L'etiqueta és a l'última columna."""
    train_features = train[:, :-1]
    error = 0
    for instance in test:
        distances = train_knn(instance[:-1], train_features)
        prediccio = predict_knn(train, distances, k)
        error += abs(prediccio - instance[-1])
    return error / len(test)


if __name__ == "__main__":
    from dataload import train, test

    print(f"Percentatge d'encerts: {evaluate(train, test, k=25):.4f}")
    