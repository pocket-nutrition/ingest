"""pocket-nutrition-ingest pipeline entry point.

Prerequisites:
  - Redis must be populated by pocket-nutrition-community (knowledge cache loaded)
  - the source tables (ciqual_foods, bls_foods, efsa_fcdb_foods...) must be loaded by pocket-nutrition-data
  - Elasticsearch must be reachable at ELASTICSEARCH_URL

Steps:
  1. gather       — raw profiles, raw/cooked studies, yields and retentions from Redis and PostgreSQL
  2. model        — cooking model and its benchmark, export model.joblib and training_pairs
  3. index_search — build product_search (labels + nutrients for canonical + OFF products), and
                    write it without the OFF products to files next to the model
"""

import logging

from pipeline.index_export import clear_export
from pipeline.index_search import run as index_search
from pipeline.train import MODEL_OUTPUT_PATH, train_and_export
from pipeline.transform import build_cooking_data

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def run() -> None:
    log.info("Step 1/3: gathering raw profiles and cooking studies")
    data = build_cooking_data()

    log.info("Step 2/3: building the cooking model")
    # The files of the last run go first: they never sit next to a model they do not match.
    clear_export(MODEL_OUTPUT_PATH.parent)
    artifact = train_and_export(data)

    log.info("Step 3/3: indexing Knowledge catalogue into Elasticsearch")
    index_search(profiles=data.profiles, yields=artifact["published_yields"], export_dir=MODEL_OUTPUT_PATH.parent)

    log.info("Pipeline complete")


if __name__ == "__main__":
    run()
