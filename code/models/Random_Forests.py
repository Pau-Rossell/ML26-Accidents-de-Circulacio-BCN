import numpy as np

def best_split(data, features, min_leaf):
    columns, result = data[:, :-1], data[:, -1]
    best, best_error = None, 99
    for f in features:
        for t in np.unique(columns[:, f])[:-1]:
            left = columns[:, f] <= t
            right = columns[:, f] > t
            if left.sum() < min_leaf or len(left) - left.sum() < min_leaf:
                continue
            error = ((result[left] - result[left].mean()) ** 2).sum() + ((result[right] - result[right].mean()) ** 2).sum()
            if error < best_error:
                best, best_error = (f, t), error
    return best


def build_tree(data, rng, max_depth = 6, min_leaf = 20, max_features = 1, depth = 0):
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


def predict_tree(tree, instance):
    node = tree
    while type(node) == tuple:
        f, t, left, right = node
        if instance[f] <= t:
            node = left
        else:
            node = right
    return node


def train_rf(data, n_trees=100, seed=0):
    rng = np.random.default_rng(seed)
    trees = []
    for x in range(n_trees):
        idx = rng.integers(0, len(data), size=len(data))
        tree = build_tree(data[idx], rng)
        trees.append(tree)
    return trees


def predict_rf(trees, instance):
    total = 0
    for tree in trees:
        total += predict_tree(tree, instance)
    return total / len(trees)


def evaluate(trees, test):
    error = 0
    for instance in test:
        prediction = predict_rf(trees, instance[:-1])
        real = instance[-1]
        error += abs(prediction - real)
    return error / len(test)


if __name__ == "__main__":
    from dataload import train, test
    trees = train_rf(train)
    baseline = 0
    for instance in test:
        baseline += abs(train[:, -1].mean() - instance[-1])
    baseline = baseline / len(test)
    print("MAE (Baseline):", baseline)
    print("MAE (Random Forest):", evaluate(trees, test))