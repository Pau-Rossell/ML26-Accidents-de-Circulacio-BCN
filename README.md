# ML26-Accidents-de-Circulacio-BCN
Predicció i anàlisi d'accidents de trànsit a Barcelona (2010–2025) amb aprenentatge automàtic a partir de dades obertes de la Guàrdia Urbana i l'Ajuntament de Barcelona. Projecte de Fonaments de l'Aprenentatge Automàtic 2026. Grau en Intel·ligència Artificial. Universitat Autònoma de Barcelona.

## Estructura del projecte

```text
code/                              Notebooks i models
├── 1_EDA_preliminar.ipynb          Exploració de les dades
├── 2_Data_Cleanup.ipynb           Neteja i unificació dels fitxers anuals
├── 3_Baseline_evaluation.ipynb    Models amb vehicles i cap de setmana
├── 4_Time_feature_incorporation.ipynb  Experiments amb l'hora, el dia i el mes
├── 5_ Neighborhoods.ipynb         Experiments amb el barri
├── 6_Coordinates.ipynb            Experiments amb les coordenades
├── 7_Time_and_location.ipynb      Comparació de temps i ubicació
└── models/                        Codi dels models i càrrega de dades
    ├── dataload.py                Càrrega, índex de gravetat i partició
    ├── knn.py                     Regressió amb KNN
    ├── linear_regression.py       Regressió lineal
    ├── Regression_Tree.py         Arbre de regressió
    └── Random_Forests.py          Bosc aleatori
data/
├── raw/                           CSV anuals originals
└── clean/                         CSV generats, inclosos Every_year.csv i Noms_barris.csv
resources/
├── figures/eda/                   Figures de l'exploració
└── results/                       Resultats dels experiments
    └── regression-results.csv     Mètriques per configuració
report/
├── accidents.tex                  Font LaTeX de l'informe
├── accidents.pdf                  Informe compilat
└── *.png                          Figures incloses a l'informe
```
