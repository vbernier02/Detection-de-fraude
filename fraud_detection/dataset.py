"""
Lancer depuis la racine du projet :
    python -m fraud_detection.dataset
"""
from pyspark.sql import DataFrame
from pyspark.sql.functions import col, count, sum as spark_sum
from pyspark.sql.types import DoubleType, IntegerType, StringType, StructField, StructType

from .config import (KEPT_TYPES, RAW_DATA_PATH, SEED, SPLIT_METHOD, TEMPORAL_CUT, TEST_FRACTION, TEST_PATH, TRAIN_PATH, get_spark)

# Schéma explicite pour éviter les passages supplémentaires sur les 6M de lignes.
# remplace les noms de l'en-tête du CSV (même ordre de colonnes).
RAW_SCHEMA = StructType([
    StructField("step", IntegerType()),
    StructField("type", StringType()),
    StructField("amount", DoubleType()),
    StructField("nameOrig", StringType()),
    StructField("oldbalanceOrg", DoubleType()),
    StructField("newbalanceOrig", DoubleType()),
    StructField("nameDest", StringType()),
    StructField("oldbalanceDest", DoubleType()),
    StructField("newbalanceDest", DoubleType()),
    StructField("isFraud", IntegerType()),
    StructField("isFlaggedFraud", IntegerType()),
])


def load_raw(spark) -> DataFrame:
    #Lit le CSV brut
    return spark.read.option("header", "true").schema(RAW_SCHEMA).csv(str(RAW_DATA_PATH))


def filter_types(df: DataFrame) -> DataFrame:
    #Garde les types de transaction choisis dans config.KEPT_TYPES
    if KEPT_TYPES:
        df = df.filter(col("type").isin(KEPT_TYPES))
    return df


def add_features(df: DataFrame) -> DataFrame:
    """Crée les variables de cohérence des soldes et ne garde que les colonnes utiles

    Retirées : nameOrig, nameDest (identifiants) et isFlaggedFraud (quasi toujours 0)
    Conservés : les 4 soldes bruts, en plus des variables créées
    """
    return (df
            # 0 si le compte émetteur est débité exactement du montant
            .withColumn("errorBalanceOrig", col("newbalanceOrig") + col("amount") - col("oldbalanceOrg"))
            # 0 si le compte destinataire est crédité exactement du montant
            .withColumn("errorBalanceDest", col("oldbalanceDest") + col("amount") - col("newbalanceDest"))
            # 1 si le compte émetteur est vidé
            .withColumn("origEmptied", (col("newbalanceOrig") == 0).cast("int"))
            # 1 si les soldes du destinataire sont nuls avant et après
            .withColumn("destZero", ((col("oldbalanceDest") == 0) & (col("newbalanceDest") == 0)).cast("int"))
            .select("step", "type", "amount",
                    "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest",
                    "errorBalanceOrig", "errorBalanceDest", "origEmptied", "destZero",
                    "isFraud"))


def split_train_test(df: DataFrame):
    #Découpe en (train, test) selon config.SPLIT_METHOD
    if SPLIT_METHOD == "temporal":
        return df.filter(col("step") <= TEMPORAL_CUT), df.filter(col("step") > TEMPORAL_CUT)

    # "stratified" : chaque classe est découpée séparément avec la même proportion
    weights = [1 - TEST_FRACTION, TEST_FRACTION]
    fraud_train, fraud_test = df.filter(col("isFraud") == 1).randomSplit(weights, seed=SEED)
    normal_train, normal_test = df.filter(col("isFraud") == 0).randomSplit(weights, seed=SEED)
    return fraud_train.union(normal_train), fraud_test.union(normal_test)


def print_summary(name: str, df: DataFrame) -> None:
    #Affiche le nombre de lignes, de fraudes et le taux de fraude
    n, n_fraud = df.agg(count("*"), spark_sum("isFraud")).first()
    print(f"{name} : {n:,} lignes, {n_fraud:,} fraudes ({n_fraud / n:.3%})")


def main() -> None:
    spark = get_spark("Fraude-Preparation")

    df = add_features(filter_types(load_raw(spark))).cache()  # cache pour découpage reproductible
    train, test = split_train_test(df)

    train.write.mode("overwrite").parquet(str(TRAIN_PATH))
    test.write.mode("overwrite").parquet(str(TEST_PATH))

    # Contrôle sur les fichiers écrits
    print(f"Découpage : {SPLIT_METHOD} | types : {KEPT_TYPES or 'tous'}")
    print_summary("Train", spark.read.parquet(str(TRAIN_PATH)))
    print_summary("Test ", spark.read.parquet(str(TEST_PATH)))

    spark.stop()


if __name__ == "__main__":
    main()
