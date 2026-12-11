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
    return most_common(neighbor_labels)


def evaluate(train: np.ndarray, test: np.ndarray, k: int = 5) -> float:
    """Retorna la proporció d'encerts. L'etiqueta és a l'última columna."""
    train_features = train[:, :-1]
    correct = 0
    for instance in test:
        distances = train_knn(instance[:-1], train_features)
        prediccio = predict_knn(train, distances, k)
        if prediccio == instance[-1]:
            correct += 1
    return correct / len(test)


if __name__ == "__main__":
    from dataload import train, test

    print(f"Percentatge d'encerts: {evaluate(train, test):.2%}")
