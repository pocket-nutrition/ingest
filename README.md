# Pocket Nutrition Ingest

Python training pipeline for [Pocket Nutrition](https://pocketnutrition.org). Reads the ingredient knowledge base out of Redis and raw nutrient source tables out of PostgreSQL, builds a cooking model that predicts nutrient values after cooking, and publishes an Elasticsearch search index used to resolve ingredient names to canonical profiles.

This repository is a pure **consumer** in the wider Pocket Nutrition pipeline: it never writes back to Redis and never modifies the raw source tables it reads from (`ciqual_foods`, `bls_foods`, `efsa_fcdb_foods`, `off_products`, ...). Its only outputs are a derived PostgreSQL table (`training_pairs`), a model artifact file, and an Elasticsearch index with its export files.

## Prerequisites

| Dependency | Purpose |
|------------|---------|
| Redis | Knowledge cache (ingredients, source mappings, cooking relationships), materialised by `pocket-nutrition/community` |
| PostgreSQL | Raw nutrient source tables, loaded by `pocket-nutrition/data` |
| Elasticsearch | Destination for the `product_search` index |

See `.env.example` for the full list of environment variables (`DATABASE_URL`, `REDIS_URL`, `ELASTICSEARCH_URL`, `MODEL_OUTPUT_PATH`).

## Pipeline steps

The entry point is `pipeline/main.py`, which runs three steps in order (`python -m pipeline.main`):

| Step | Module | What it does | Output |
|------|--------|---------------|--------|
| 1. gather | `pipeline/transform.py` | Collects the raw profile of each food, the studies that compare its raw and cooked rows in one national table, and the measured yields and retentions of the knowledge base. | In memory |
| 2. model | `pipeline/train.py`, `pipeline/cooking_model.py` | Averages the studies of each food and cooking method. For a food nobody studied, estimates the change from its food group, corrected by a small XGBoost model. Every estimate is checked on foods the model did not see, and the benchmark is logged. | `model.joblib`, and the `training_pairs` table (what the model answers, rebuilt each run) |
| 3. index_search | `pipeline/index_search.py` | Rebuilds the `product_search` Elasticsearch index: ingredients, recipes and Open Food Facts products, swapped in at once through an alias. Also writes the index, without the Open Food Facts products, to files next to the model. | `product_search` index and its export files |

## Running locally

```bash
pip install -r requirements.txt

export DATABASE_URL=postgresql://user:password@localhost:5432/pocket_nutrition
export REDIS_URL=redis://localhost:6379/2
export ELASTICSEARCH_URL=http://localhost:9200
export MODEL_OUTPUT_PATH=./models/model.joblib

# Full pipeline (all 3 steps)
python -m pipeline.main

# Search index only (step 3, useful when the model doesn't need retraining)
python -m pipeline.index_search
```

Or with Docker:

```bash
docker build -t pocket-nutrition-ingest .
docker run --env-file .env pocket-nutrition-ingest
```

## Testing

```bash
pip install -r requirements.txt pytest
pytest tests/ -v
```

Tests are unit-level only (no live database, Redis, or Elasticsearch required) — external clients are mocked.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for dev setup, running individual pipeline steps, and
the PR workflow.

## License

AGPL-3.0. See [LICENSE](./LICENSE).
