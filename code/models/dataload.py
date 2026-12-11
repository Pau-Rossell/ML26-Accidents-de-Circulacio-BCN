from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"


def load_data(year: int):
    data = pd.read_csv(DATA_DIR / f"{year}.csv", encoding="cp1252")
    data["Cap de setmana"] = (data["Dia de setmana"] >= 6).astype(int)
    data["Morts i greus"] = data["Número de morts"] + data["Número de lesionats greus"]
    return data[["Cap de setmana", "Número de vehicles implicats", "Morts i greus"]].to_numpy()


train = load_data(2010)
test = load_data(2011)
