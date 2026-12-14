### 
# Regressió lineal multiple amb gradient descent
# Model predictiu que fara prediccions de Index de gravetat, inicialment amb dues variables:
#   1. Cap de setmana -> 0(no cap de setmana) o 1(cap de setmana)
#   2. Nombre de vehicles implicats -> int
# ###

from dataload import train, test
import numpy as np
import pandas as pd

def train_model(X_train, y_train, alpha=0.1):
    w = np.zeros(X_train.shape[1])
    m = len(X_train)

    for _ in range(1000000):
        errors = X_train @ w - y_train  # @ fa multiplicacio matricicial
        gradient = X_train.T @ errors / m
        w = w - alpha * gradient
    return w

def evaluate(model, X_test, y_test):
    pred = X_test @ model
    mae = np.abs(pred - y_test).mean()

    print("Pesos:", model)
    print(f"MAE regressió: {mae:.4f}")

X_test = test[:, :-1]    #ens quedem nomes amb les dues primeres columnes
y_test = test[:,-1]      #els targets

X_train = train[:, :-1]
y_train = train[:,-1]


model = train_model(X_train, y_train, alpha=0.1)
evaluate(model, X_test, y_test)


