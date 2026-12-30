import os
from pathlib import Path

from pyspark.sql import SparkSession


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "paysim_dataset.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TRAIN_PATH = PROCESSED_DIR / "train.parquet"
TEST_PATH = PROCESSED_DIR / "test.parquet"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

SEED = 9

KEPT_TYPES = None
#KEPT_TYPES = ["TRANSFER", "CASH_OUT"] toutes les fraudes, 2,77 M de lignes 

SPLIT_METHOD = "stratified"
TEST_FRACTION = 0.2   # pour stratified
TEMPORAL_CUT = 600    # si on fait avec "temporal"

DRIVER_MEMORY = "4g"
SHUFFLE_PARTITIONS = 16


def get_spark(app_name="Fraude-PaySim"):
    os.environ.pop("SPARK_HOME", None)
    return (SparkSession.builder
            .appName(app_name)
            .master("local[*]")
            .config("spark.driver.memory", DRIVER_MEMORY)
            .config("spark.sql.shuffle.partitions", str(SHUFFLE_PARTITIONS))
            .getOrCreate())
