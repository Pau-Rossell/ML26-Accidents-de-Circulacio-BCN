from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"

def load_data(year: int):
    data = pd.read_csv(f"../../data/raw/{year}.csv", encoding="cp1252")
    data["Cap de setmana"] = (data["Dia de setmana"] >= 6).astype(int)
    data["Índex de gravetat"] = (data["Número de morts"] + 0.8 * data["Número de lesionats greus"]
                                 + 0.25 * data["Número de lesionats lleus"])
    return data[["Cap de setmana", "Número de vehicles implicats", "Índex de gravetat"]].to_numpy()


train = load_data(2010)
test = load_data(2011)
