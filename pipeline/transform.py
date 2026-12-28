"""Gather what is known about cooking: raw profiles, raw/cooked studies, yields, retentions."""
from __future__ import annotations

import logging
from collections import Counter
from typing import NamedTuple

from pipeline.catalogue import food_group_of
from pipeline.cooking_studies import STUDY_METHODS, Study, deduced_yield, studies_of
from pipeline.inheritance import with_inherited_profiles
from pipeline.knowledge_store import fetch_ingredients, fetch_relationships
from pipeline.leaching import WEIGHT_NOT_DEDUCED, is_fresh_vegetable
from pipeline.sync_variants import load_rows_by_ingredient, profiles_of
from pipeline.utils import knowledge_yields

log = logging.getLogger(__name__)

Pair = tuple[str, str]  # (ingredient_id, cooking_method)

# A relationship a variant inherits from its parent food is a copy, not a study of its own.
_INHERITED_SOURCE = "variant"


class CookingData(NamedTuple):
    """Everything the model is built from."""

    ingredients: dict[str, dict]               # Knowledge catalogue
    profiles: dict[str, dict]                  # raw profile per ingredient
    studies: dict[Pair, list[Study]]           # raw/cooked studies per ingredient and method
    yields: dict[str, dict[str, float]]        # Knowledge yield per ingredient and method
    studied_yields: dict[Pair, float]          # yield of the pairs studied on the food itself
    retentions: dict[Pair, dict[str, float]]   # Knowledge nutrient retention per pair
    studied_retentions: frozenset[Pair]        # the retentions that are not inherited
    fresh_vegetables: frozenset[str] = frozenset()  # they lose dry matter in water (pipeline.leaching)


def build_cooking_data() -> CookingData:
    relationships = fetch_relationships()
    if not relationships:
        raise RuntimeError(
            "No relationships found in Redis — ensure community is loaded "
            "(Reload button in UI or POST /admin/reload)."
        )
    log.info("Fetched %d relationships from knowledge cache", len(relationships))

    ingredients = fetch_ingredients()
    log.info("Fetched %d ingredient records from knowledge cache", len(ingredients))

    rows = load_rows_by_ingredient()
    return assemble(ingredients, relationships, rows)


def assemble(ingredients: dict[str, dict], relationships: list[dict], rows: dict) -> CookingData:
    """CookingData from the catalogue, its relationships and the mapped source rows."""
    profiles = with_inherited_profiles(profiles_of(rows), ingredients)

    studies: dict[Pair, list[Study]] = {}
    for ingredient_id, ingredient_rows in rows.items():
        # A food without energy is not answered: its studies would train nothing.
        if (profiles.get(ingredient_id) or {}).get("energy_kcal") is None:
            continue
        for method in STUDY_METHODS:
            pair_studies = studies_of(ingredient_rows, method)
            if pair_studies:
                studies[(ingredient_id, method)] = pair_studies
    log.info(
        "Raw/cooked studies: %d (ingredient, method) pairs on %d ingredients, %d studies",
        len(studies), len({pair[0] for pair in studies}), sum(len(s) for s in studies.values()),
    )

    tables = Counter(study.source for pair_studies in studies.values() for study in pair_studies)
    log.info("Studies per table: %s", ", ".join(f"{source} {count}" for source, count in tables.most_common()))

    # Knowledge's yields, the same ones the apps get from the search index.
    yields = knowledge_yields(relationships, ingredients)

    # What the model learns the weight change from: Knowledge's yield when the pair has a study
    # of its own (a variant's inherited yield is a copy), else the one its table rows give.
    studied_yields: dict[Pair, float] = {}
    retentions: dict[Pair, dict[str, float]] = {}
    studied_retentions: set[Pair] = set()
    for rel in relationships:
        raw_id, method, yield_factor = rel.get("raw_id"), rel.get("cooking_method"), rel.get("yield_factor")
        if not raw_id or not method:
            continue
        inherited = rel.get("source") == _INHERITED_SOURCE
        if rel.get("nutrient_retention"):
            retentions[(raw_id, method)] = dict(rel["nutrient_retention"])
            if not inherited:
                studied_retentions.add((raw_id, method))
        if yield_factor and float(yield_factor) > 0 and not inherited:
            studied_yields[(raw_id, method)] = float(yield_factor)
    fresh_vegetables = frozenset(
        ingredient_id for ingredient_id, raw in profiles.items()
        if is_fresh_vegetable(food_group_of(ingredients.get(ingredient_id)), raw)
    )
    for pair, pair_studies in studies.items():
        if pair[0] not in fresh_vegetables or pair[1] not in WEIGHT_NOT_DEDUCED:
            studied_yields.setdefault(pair, deduced_yield(pair_studies))

    return CookingData(
        ingredients, profiles, studies, yields, studied_yields, retentions, frozenset(studied_retentions),
        fresh_vegetables,
    )
