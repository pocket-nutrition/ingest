"""Build the cooking model artifact (model.joblib) and the table Community shows it from."""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import joblib

from pipeline.cooking import COOKING_METHODS, GENERIC_METHOD, YIELD_ESTIMATED, cook
from pipeline.cooking_model import (
    build_estimator,
    cooking_vectors,
    example_support,
    examples_of,
    family_retention,
    feature_spec_of,
    food_group_of,
    log_benchmark,
    served_yields,
    support_reference,
)
from pipeline.db import NUTRIENT_COLUMNS
from pipeline.transform import CookingData, build_cooking_data
from pipeline.utils import answered_method

log = logging.getLogger(__name__)

MODEL_OUTPUT_PATH = Path(os.getenv("MODEL_OUTPUT_PATH", "/models/model.joblib"))
MODEL_VERSION = "3.0"

TARGET_COLUMNS = list(NUTRIENT_COLUMNS)

_SELF_CHECK_CASES = 3  # of each kind: studied, estimated


def raw_index_of(profiles: dict[str, dict]) -> dict[str, dict]:
    """The raw profile of each food: what ml answers with when its caller sends none.

    A profile without energy is left out: the food has a few measured nutrients
    and nothing to count calories with, and ml served it as 0 kcal.
    """
    return {
        ingredient_id: {col: profile[col] for col in TARGET_COLUMNS if profile.get(col) is not None}
        for ingredient_id, profile in profiles.items()
        if profile.get("energy_kcal") is not None
    }


def _self_check(artifact: dict, data: CookingData) -> list[dict]:
    """A few answers of this artifact, for ml to replay at startup (see pipeline/cooking.py)."""
    studied: list[tuple[str, str]] = []
    estimated: list[tuple[str, str]] = []
    leaching: list[tuple[str, str]] = []  # vegetables that lose dry matter into the water
    for ingredient_id in sorted(artifact["raw_index"]):
        for method in COOKING_METHODS:
            vector = artifact["cooking_vectors"].get(ingredient_id, {}).get(method) or {}
            bucket = leaching if vector.get("kept") else studied if vector.get("studies") else estimated
            if len(bucket) < _SELF_CHECK_CASES and not any(ingredient_id == seen for seen, _ in bucket):
                bucket.append((ingredient_id, method))
    cases = []
    for ingredient_id, method in studied + estimated + leaching:
        raw = artifact["raw_index"][ingredient_id]
        group = food_group_of(data.ingredients.get(ingredient_id))
        cooked = cook(artifact, ingredient_id, method, group, raw)
        cases.append({
            "ingredient_id": ingredient_id, "method": method, "food_group": group, "raw": raw,
            "per_raw": cooked.per_raw, "yield_factor": cooked.yield_factor,
        })
    return cases


def published_yields(artifact: dict, data: CookingData) -> dict[str, dict[str, float]]:
    """ingredient → method → yield, for the search index the apps read.

    The yields the model serves, plus the estimated one wherever a food has none for a method:
    an app that converts a weight between raw and cooked then uses the number ml uses.
    Yields borrowed from another method are left out, the apps borrow them the same way. A
    generic "cooked" yield is added for fresh vegetables alone, whose every method has a yield:
    for another food the apps would borrow it for methods the model leaves unchanged.
    """
    yields = {ingredient_id: dict(methods) for ingredient_id, methods in artifact["yield_factors"].items()}
    for ingredient_id, raw in artifact["raw_index"].items():
        group = food_group_of(data.ingredients.get(ingredient_id))
        for method in COOKING_METHODS:
            cooked = cook(artifact, ingredient_id, method, group, raw)
            if cooked.yield_basis == YIELD_ESTIMATED:
                yields.setdefault(ingredient_id, {})[method] = round(cooked.yield_factor, 4)
        if ingredient_id in data.fresh_vegetables:
            cooked = cook(artifact, ingredient_id, GENERIC_METHOD, group, raw)
            yields.setdefault(ingredient_id, {})[GENERIC_METHOD] = round(cooked.yield_factor, 4)
    return yields


def build_artifact(data: CookingData) -> dict:
    """Everything ml needs to cook a food: what its studies say, and the estimate for the rest."""
    examples = examples_of(data)
    if not examples:
        raise RuntimeError("No studied (ingredient, method) pair — check relationships and cooked mappings")
    spec = feature_spec_of(examples)
    log.info(
        "Learning from %d studied pairs: %d with a yield, %d with a fat change",
        len(examples), sum(e.yield_factor is not None for e in examples),
        sum(e.fat_kept is not None for e in examples),
    )
    estimator, report = build_estimator(examples, spec)
    vectors = cooking_vectors(data, estimator)
    support = example_support(examples)
    artifact = {
        "model_version": MODEL_VERSION,
        "target_columns": list(TARGET_COLUMNS),
        **estimator,
        "cooking_vectors": vectors,
        "family_retention": family_retention(data),
        "yield_factors": served_yields(data, estimator),
        "raw_index": raw_index_of(data.profiles),
        "usual_methods": {
            ingredient_id: method
            for ingredient_id, ingredient in data.ingredients.items()
            if (method := answered_method(ingredient))
        },
        "absorption_factors": {
            ingredient_id: ingredient["absorption_factors"]
            for ingredient_id, ingredient in data.ingredients.items()
            if ingredient.get("absorption_factors")
        },
        "example_support": support,
        "example_support_reference": support_reference(support),
        "benchmark": report,
    }
    artifact["self_check"] = _self_check(artifact, data)
    artifact["published_yields"] = published_yields(artifact, data)
    log.info(
        "Artifact: %d foods with a raw profile, %d (food, method) pairs studied in the tables, "
        "%d foods with a yield, example support reference %.1f",
        len(artifact["raw_index"]),
        sum(bool(v.get("studies")) for by_method in vectors.values() for v in by_method.values()),
        len(artifact["yield_factors"]), artifact["example_support_reference"],
    )
    log_benchmark(artifact["benchmark"])
    return artifact


def training_pairs(artifact: dict, data: CookingData) -> list[dict]:
    """One row per food and method for `training_pairs`: what the model answers, and on what basis.

    Community shows this table on each ingredient page. `is_theoretical` is true when nobody
    studied the food cooked this way: the row is then an estimate.
    """
    rows = []
    for ingredient_id, raw in artifact["raw_index"].items():
        group = food_group_of(data.ingredients.get(ingredient_id))
        for method in COOKING_METHODS:
            cooked = cook(artifact, ingredient_id, method, group, raw)
            rows.append({
                "source": "studied" if cooked.studied else "estimated",
                "food_name": ingredient_id,
                "cooking_method": method,
                "raw_profile": json.dumps(raw),
                "cooked_profile": json.dumps({col: round(value, 4) for col, value in cooked.per_raw.items()}),
                "food_group": group,
                "yield_f": round(cooked.yield_factor, 4),
                "is_theoretical": not cooked.studied,
            })
    return rows


def _persist_pairs(rows: list[dict]) -> None:
    from pipeline.db import TrainingPair, engine, init_training_tables

    init_training_tables()
    with engine.begin() as conn:
        conn.execute(TrainingPair.__table__.insert(), rows)
    log.info(
        "Wrote %d rows to training_pairs (%d studied, %d estimated)",
        len(rows), sum(not row["is_theoretical"] for row in rows), sum(row["is_theoretical"] for row in rows),
    )


def train_and_export(data: CookingData | None = None) -> dict:
    """Build the artifact, write it and the pairs table; returns the artifact."""
    data = data or build_cooking_data()
    artifact = build_artifact(data)
    _persist_pairs(training_pairs(artifact, data))
    MODEL_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, MODEL_OUTPUT_PATH)
    log.info("Model artifact v%s saved to %s", MODEL_VERSION, MODEL_OUTPUT_PATH)
    return artifact
