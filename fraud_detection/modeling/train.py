import math
import time

import pandas as pd
from pyspark import StorageLevel
from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import OneHotEncoder, StandardScaler, StringIndexer, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.ml.linalg import Vectors
from pyspark.ml.tuning import ParamGridBuilder, TrainValidationSplit
from pyspark.sql.functions import avg, col, count, lit, sum as spark_sum, udf, when
from pyspark.sql.types import DoubleType
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..config import FIGURES_DIR, PROJECT_ROOT, SEED, TEST_PATH, TRAIN_PATH, get_spark
# Paramètres
#-------------

# On peut test un seuil 0.8 (conséquence : + précision et - rappel)
THRESHOLD = 0.5
# Pour la rapidité mais augmentable
TUNE_FRACTION = 0.3

# nombre de clusters du K-Means
K = 8

# Grilles d'hyperparamètres
LR_REG_PARAMS = [0.0, 0.01]
RF_DEPTHS = [5, 10]
RF_TREES = [20, 50]

NUMERIC_COLS = ["step", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest",
                "errorBalanceOrig", "errorBalanceDest", "origEmptied", "destZero"]
REPORTS_DIR = PROJECT_ROOT / "reports"
CURVES = {} 

# Données et variables
#---------------------
def build_prep_pipeline() -> Pipeline:
    """type -> one-hot, assemblage des variables ('features_raw'), puis standardisation ('features')."""
    return Pipeline(stages=[
        StringIndexer(inputCol="type", outputCol="type_idx"),
        OneHotEncoder(inputCols=["type_idx"], outputCols=["type_vec"], dropLast=False),
        VectorAssembler(inputCols=NUMERIC_COLS + ["type_vec"], outputCol="features_raw"),
        StandardScaler(inputCol="features_raw", outputCol="features", withMean=False, withStd=True),
    ])


def feature_names(df, vector_col):
    """Noms des variables d'une colonne vecteur, dans l'ordre."""
    attrs = df.schema[vector_col].metadata["ml_attr"]["attrs"]
    flat = [a for group in attrs.values() for a in group]
    return [a["name"] for a in sorted(flat, key=lambda a: a["idx"])]


# distance au centroïde pour K-Means
#-----------------------------------
def add_kmeans_features(df, km_model):
    #Ajoute 'cluster' et 'distance'
    centers = [Vectors.dense(c) for c in km_model.clusterCenters()]
    distance = udf(lambda v, c: float(math.sqrt(Vectors.squared_distance(v, centers[c]))), DoubleType())
    return km_model.transform(df).withColumn("distance", distance(col("features"), col("cluster")))

# Réglage des hyperparamètres
#---------------------------
def tune(estimator, grid, train_df):
    evaluator = BinaryClassificationEvaluator(labelCol="isFraud", metricName="areaUnderPR")
    sample = train_df.sample(TUNE_FRACTION, seed=SEED) if TUNE_FRACTION < 1 else train_df
    tvs = TrainValidationSplit(estimator=estimator, estimatorParamMaps=grid, evaluator=evaluator, trainRatio=0.75, seed=SEED)

    t0 = time.time()
    tvs_model = tvs.fit(sample)
    t_tune = time.time() - t0
    best = max(range(len(grid)), key=lambda i: tvs_model.validationMetrics[i])
    best_params = grid[best]
    print("  PR-AUC de validation par combinaison :", [round(m, 4) for m in tvs_model.validationMetrics])
    print("  Meilleurs paramètres :", {p.name: v for p, v in best_params.items()})

    t0 = time.time()
    model = estimator.copy(best_params).fit(train_df)
    t_fit = time.time() - t0
    return model, best_params, t_tune, t_fit


# Évaluation
#-----------
def evaluate(name, scored, threshold, t_tune, t_fit):
    #Métriques sur le test. 'scored' contient 'score' (plus élevé = plus suspect) et 'isFraud'
    scored = scored.select("score", "isFraud").persist(StorageLevel.DISK_ONLY)
    pr_auc = BinaryClassificationEvaluator(labelCol="isFraud", rawPredictionCol="score", metricName="areaUnderPR").evaluate(scored)
    roc_auc = BinaryClassificationEvaluator(labelCol="isFraud", rawPredictionCol="score", metricName="areaUnderROC").evaluate(scored)
    flagged, fraud = col("score") >= threshold, col("isFraud") == 1
    r = scored.agg(
        spark_sum(when(flagged & fraud, 1).otherwise(0)).alias("tp"),
        spark_sum(when(flagged & ~fraud, 1).otherwise(0)).alias("fp"),
        spark_sum(when(~flagged & fraud, 1).otherwise(0)).alias("fn"),
        spark_sum(when(~flagged & ~fraud, 1).otherwise(0)).alias("tn"),
    ).first()
    tp, fp, fn, tn = r["tp"], r["fp"], r["fn"], r["tn"]
    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    result = {"modele": name, "PR_AUC": pr_auc, "ROC_AUC": roc_auc, "precision": precision, "rappel": recall,
              "F1": f1, "accuracy": (tp + tn) / (tp + fp + fn + tn), "TP": tp, "FP": fp, "FN": fn, "TN": tn,
              "temps_reglage_s": t_tune, "temps_fit_s": t_fit}
    CURVES[name] = pr_curve(scored)
    scored.unpersist()
    return result


def proba_score(pred_df):
    return pred_df.withColumn("score", vector_to_array(col("probability"))[1])

def pr_curve(scored, n_points=200):
    fraud_scores = np.sort(scored.filter(col("isFraud") == 1).select("score").toPandas()["score"].to_numpy())[::-1]
    thresholds = fraud_scores[np.unique(np.linspace(0, len(fraud_scores) - 1, n_points).astype(int))]
    counts = scored.filter(col("isFraud") == 0).agg(
        *[spark_sum((col("score") >= float(t)).cast("long")).alias(f"t{i}") for i, t in enumerate(thresholds)]).first()
    fp = np.array([counts[f"t{i}"] for i in range(len(thresholds))], dtype=float)
    tp = np.array([(fraud_scores >= t).sum() for t in thresholds], dtype=float)
    return tp / len(fraud_scores), tp / (tp + fp)

def plot_pr_curves(curves):
    #Enregistre la figure des courbes précision-rappel de tous les modèles
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(9, 6))
    for name, (recall, precision) in curves.items():
        plt.plot(recall, precision, marker="o" if len(recall) == 1 else None, label=name, linestyle="--" if "Hybride" in name else "-")
    plt.xlabel("Rappel")
    plt.ylabel("Précision")
    plt.title("Courbes précision-rappel (jeu de test)")
    plt.ylim(0, 1.05)
    plt.grid(True)
    plt.legend(loc="center left")
    plt.savefig(FIGURES_DIR / "courbes_precision_rappel.png", dpi=150, bbox_inches="tight")
    plt.close()

def analyse_erreurs(scored, model_name, max_rows=100):
    fraudes = (scored.filter(col("isFraud") == 1)
               .withColumn("statut", when(col("score") >= THRESHOLD, "détectée").otherwise("manquée")))
    resume = (fraudes.groupBy("statut", "type")
              .agg(count("*").alias("n"), avg("amount").alias("montant_moyen"),
                   avg("errorBalanceOrig").alias("errorBalanceOrig_moyenne"),
                   avg("origEmptied").alias("origEmptied_moyenne"), avg("destZero").alias("destZero_moyenne"))
              .orderBy("statut", "type").toPandas())
    print(f"\nFraudes détectées / manquées ({model_name}) :")
    print(resume.round(3).to_string(index=False))

    manquees = scored.filter((col("isFraud") == 1) & (col("score") < THRESHOLD)).limit(max_rows)
    fausses_alertes = scored.filter((col("isFraud") == 0) & (col("score") >= THRESHOLD)).limit(max_rows)
    erreurs = manquees.union(fausses_alertes).toPandas()
    erreurs["erreur"] = np.where(erreurs["isFraud"] == 1, "fraude manquée", "fausse alerte")
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    erreurs.round(4).to_csv(REPORTS_DIR / "erreurs_random_forest.csv", index=False)
    print(f"{len(erreurs)} erreurs enregistrées dans reports/erreurs_random_forest.csv "
          f"(fraudes manquées : {int((erreurs['isFraud'] == 1).sum())}, fausses alertes : {int((erreurs['isFraud'] == 0).sum())})")

def save_results(results):
    # écrit le tableau des résultats
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).round(4).to_csv(REPORTS_DIR / "resultats_modeles.csv", index=False)


def top_importances(model, names, model_name, n=10):
    #Affiche et retourne les importances de variables pour Random Forest
    imp = pd.DataFrame({"modele": model_name, "variable": names, "importance": model.featureImportances.toArray()})
    imp = imp.sort_values("importance", ascending=False)
    print(f"\nImportance des variables ({model_name}) :")
    print(imp.head(n)[["variable", "importance"]].round(4).to_string(index=False))
    return imp


#---
def main() -> None:
    spark = get_spark("Fraude-Entrainement")
    spark.sparkContext.setLogLevel("ERROR")

    train, test = spark.read.parquet(str(TRAIN_PATH)), spark.read.parquet(str(TEST_PATH))
    prep = build_prep_pipeline().fit(train)
    train_df = prep.transform(train).select("features_raw", "features", "isFraud")
    test_df = prep.transform(test).select(*test.columns, "features_raw", "features")

    n = train_df.count()
    n_fraud = train_df.filter(col("isFraud") == 1).count()
    w_fraud, w_normal = n / (2 * n_fraud), n / (2 * (n - n_fraud))
    train_df = train_df.withColumn("weight", when(col("isFraud") == 1, w_fraud).otherwise(w_normal)).cache()
    test_df = test_df.cache()
    print(f"Train : {n:,} lignes, {n_fraud:,} fraudes ({n_fraud / n:.3%}) | test : {test_df.count():,} lignes")
    print(f"Poids de classe : fraude = {w_fraud:.1f}, non-fraude = {w_normal:.2f}")

    results, importances = [], []

    # baseline
    print("\nBaseline : classe majoritaire")
    results.append(evaluate("0. Baseline (classe majoritaire)", test_df.withColumn("score", lit(0.0)), THRESHOLD, 0, 0))
    save_results(results)

    # régression logistique
    print("\nRégression logistique")
    lr = LogisticRegression(featuresCol="features", labelCol="isFraud", weightCol="weight", maxIter=50)
    lr_grid = ParamGridBuilder().addGrid(lr.regParam, LR_REG_PARAMS).build()
    lr_model, _, t_tune, t_fit = tune(lr, lr_grid, train_df)
    results.append(evaluate("1. Régression logistique", proba_score(lr_model.transform(test_df)), THRESHOLD, t_tune, t_fit))
    save_results(results)

    # Random Forest
    print("\nRandom Forest")
    rf = RandomForestClassifier(featuresCol="features_raw", labelCol="isFraud", weightCol="weight", seed=SEED)
    rf_grid = ParamGridBuilder().addGrid(rf.maxDepth, RF_DEPTHS).addGrid(rf.numTrees, RF_TREES).build()
    rf_model, rf_params, t_tune, t_fit = tune(rf, rf_grid, train_df)
    rf_scored = proba_score(rf_model.transform(test_df)).select(*test.columns, "score").persist(StorageLevel.DISK_ONLY)
    results.append(evaluate("2. Random Forest", rf_scored, THRESHOLD, t_tune, t_fit))
    save_results(results)
    analyse_erreurs(rf_scored, "Random Forest")
    rf_scored.unpersist()
    importances.append(top_importances(rf_model, feature_names(train_df, "features_raw"), "Random Forest"))


    # K-Means score d'anomalie = distance au centroïde
    print("\nK-Means")
    t0 = time.time()
    km_model = KMeans(featuresCol="features", predictionCol="cluster", k=K, seed=SEED).fit(train_df)
    t_km = time.time() - t0

    t0 = time.time()
    km_train = add_kmeans_features(train_df, km_model).drop("features").persist(StorageLevel.DISK_ONLY)
    km_train.count()
    t_km_feats = time.time() - t0
    km_test = add_kmeans_features(test_df, km_model).drop("features").persist(StorageLevel.DISK_ONLY)

    # seuil d'alerte du K-Means = on signale la proportion de transactions les plus éloignées
    # égale au taux de fraude du train
    km_threshold = km_train.approxQuantile("distance", [1 - n_fraud / n], 0.001)[0]
    results.append(evaluate("K-Means (distance au centroïde)", km_test.withColumn("score", col("distance")), km_threshold, 0, t_km))
    save_results(results)

    #  hybride = Random Forest sur les variables + distance + cluster du K-Means
    print("\nTest Hybride : K-Means + Random Forest")
    hyb_prep = Pipeline(stages=[
        OneHotEncoder(inputCols=["cluster"], outputCols=["cluster_vec"], dropLast=False, handleInvalid="keep"),
        VectorAssembler(inputCols=["features_raw", "distance", "cluster_vec"], outputCol="features_hybrid"),
    ]).fit(km_train)
    hyb_train, hyb_test = hyb_prep.transform(km_train), hyb_prep.transform(km_test)

    t0 = time.time()
    hyb_model = rf.copy(rf_params).setFeaturesCol("features_hybrid").fit(hyb_train)
    t_hyb = time.time() - t0
    results.append(evaluate("4. Hybride (K-Means + RF)", proba_score(hyb_model.transform(hyb_test)), THRESHOLD, 0, t_km + t_km_feats + t_hyb))
    importances.append(top_importances(hyb_model, feature_names(hyb_train, "features_hybrid"), "Hybride"))



    table = pd.DataFrame(results)
    print("\nRésultats sur le jeu de test :")
    print(table.round(4).to_string(index=False))

    save_results(results)
    plot_pr_curves(CURVES)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(REPORTS_DIR / "resultats_modeles.csv", index=False)
    pd.concat(importances).to_csv(REPORTS_DIR / "importances_variables.csv", index=False)
    print(f"\nFichiers écrits dans {REPORTS_DIR}")


    spark.stop()


if __name__ == "__main__":
    main()