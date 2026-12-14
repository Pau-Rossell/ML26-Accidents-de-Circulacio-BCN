from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def severity_index(deaths, serious_injuries, minor_injuries):
    """Índex amb els pesos aproximats de la DGT per tipus de víctima."""
    return deaths + 0.193 * serious_injuries + 0.0043 * minor_injuries


def load_data(year: int):
    """Carrega el conjunt reduït per als experiments de 2010 i 2011."""
    data = pd.read_csv(DATA_DIR / "raw" / f"{year}.csv", encoding="cp1252", skipinitialspace=True)
    data.columns = data.columns.str.strip()
    data["Cap de setmana"] = (data["Dia de setmana"] >= 6).astype(int)
    data["Índex de gravetat"] = severity_index(
        data["Número de morts"], data["Número de lesionats greus"], data["Número de lesionats lleus"]
    )
    return data[["Cap de setmana", "Número de vehicles implicats", "Índex de gravetat"]].to_numpy(dtype=float)


def load_clean_split(features, *, test_size=0.2, random_state=1):
    """Reparteix les dades aleatòriament dins de cada any i deixa el target al final."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    data = pd.read_csv(DATA_DIR / "clean" / "Every_year.csv", low_memory=False)
    data.columns = data.columns.str.strip()
    data["index_de_gravetat"] = severity_index(
        data["numero_morts"], data["numero_lesionats_greus"], data["numero_lesionats_lleus"]
    )

    rng = np.random.default_rng(random_state)
    data = data.sample(frac=1, random_state=rng)
    # Les files idèntiques han de quedar juntes al mateix conjunt.
    row_keys = pd.util.hash_pandas_object(data, index=False)
    groups = pd.DataFrame({"year": data["any_fitxer"], "key": row_keys}).drop_duplicates("key")
    test_keys = groups.groupby("year", dropna=False)["key"].sample(frac=test_size, random_state=rng)
    is_test = row_keys.isin(test_keys)
    if not is_test.any() or is_test.all():
        raise ValueError("test_size must leave rows in both train and test.")

    columns = [*features, "index_de_gravetat"]
    train = data.loc[~is_test, columns].to_numpy(dtype=float)
    test = data.loc[is_test, columns].to_numpy(dtype=float)
    return train, test
