# Projet Fraude

<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>

Détection de fraude avec PySpark

## Exécution du projet

Projet « Algorithmes pour le Big Data » : détection de fraude sur PaySim (~6,36 M de transactions) avec PySpark MLlib.
Modèles comparés : baseline, régression logistique, Random Forest, K-Means et hybride (K-Means + Random Forest).

**Prérequis** : Python 3.10, Java 11 ou 17 (`java -version`), PySpark 3.5.3 (installé via `requirements.txt`).

**1. Installation** (depuis la racine du projet)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
unset SPARK_HOME        # évite de charger une autre installation de Spark
```

**2. Données** : télécharger [PaySim sur Kaggle](https://www.kaggle.com/datasets/mtalaltariq/paysim-data) et placer le fichier sous le nom `data/raw/paysim_dataset.csv`.

**3. Lancement** (toujours depuis la racine du projet)

```bash
jupyter lab                                 # exploration : notebooks/01_exploration.ipynb
python -m fraud_detection.dataset           # préparation : data/processed/train.parquet et test.parquet
python -m fraud_detection.modeling.train    # entraînement, évaluation et figures
```


## Project Organization

```
├── LICENSE            <- Open-source license if one is chosen
├── Makefile           <- Makefile with convenience commands like `make data` or `make train`
├── README.md          <- The top-level README for developers using this project.
├── Rapport_Detection_Fraude.pdf <- rapport du projet
├── data
│   ├── external       <- Data from third party sources.
│   ├── interim        <- Intermediate data that has been transformed.
│   ├── processed      <- The final, canonical data sets for modeling.
│   └── raw            <- The original, immutable data dump.
│
├── models             <- Trained and serialized models, model predictions, or model summaries
│
├── notebooks          <- Jupyter notebooks. 
│   │
│   ├── 01_exploration.ipynb    <- analyse et traitement des données
│
├── pyproject.toml     <- Project configuration file with package metadata for 
│                         fraud_detection and configuration for tools like black
│
├── reports            <- Generated analysis as HTML, PDF, LaTeX, etc.
│   └── figures        <- Generated graphics and figures to be used in reporting
│
├── requirements.txt   <- The requirements file for reproducing the analysis environment, e.g.
│                         generated with `pip freeze > requirements.txt`
│
├── setup.cfg          <- Configuration file for flake8
│
└── fraud_detection    <- Source code for use in this project.
    │
    ├── __init__.py             <- Makes fraud_detection a Python module
    │
    ├── config.py               <- Store useful variables and configuration
    │
    ├── dataset.py              <- Scripts to download or generate data
    │
    ├── modeling                
        ├── __init__.py         
        └── train.py            <- Code to train models

```

--------

