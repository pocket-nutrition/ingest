"""Index the product search catalogue into Elasticsearch from the Knowledge Redis cache.

Run: python -m pipeline.index_search

Prerequisites:
  - Redis (db 2) must be populated by pocket-nutrition-community
  - Elasticsearch must be reachable at ELASTICSEARCH_URL
"""
from __future__ import annotations

import logging
import math
import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from elasticsearch import Elasticsearch, helpers
from sqlalchemy import text

from pipeline.db import NUTRIENT_COLUMNS, SessionLocal
from pipeline.index_export import write_export
from pipeline.inheritance import parent_of
from pipeline.knowledge_store import (
    fetch_ingredients,
    fetch_mappings,
    fetch_recipes,
    fetch_relationships,
    fetch_unit_volumes,
)
from pipeline.sync_variants import build_nutrient_lookup
from pipeline.utils import is_weight_only, knowledge_yields, slugify

log = logging.getLogger(__name__)

ES_URL = os.getenv("ELASTICSEARCH_URL", "http://pocket-nutrition-elasticsearch:9200")
ES_TIMEOUT = int(os.getenv("ELASTICSEARCH_TIMEOUT", "60"))
ALIAS_NAME = "product_search"
INDEX_BASE = "product_search"
_OFF_MAX_PRODUCTS: int | None = (
    int(float(os.getenv("OFF_MAX_PRODUCTS"))) if os.getenv("OFF_MAX_PRODUCTS") else None
)
_OFF_CHUNK_SIZE = 5_000

# Density of ethanol: 100 ml of a drink at 1 % vol holds 0.789 g of alcohol.
_ETHANOL_G_PER_ML = 0.789

# The largest number a `float` field holds. Elasticsearch reads a larger one as Infinity and
# refuses the whole document.
_MAX_FLOAT32 = 3.4028234663852886e38


def _f(value: float | None) -> float | None:
    """The number, or None when the index cannot hold it: NaN, Infinity, or too large for 32 bits."""
    if value is None:
        return None
    try:
        return value if math.isfinite(value) and abs(value) <= _MAX_FLOAT32 else None
    except (TypeError, ValueError):
        return None


def _first_brand(brands: str | None) -> str | None:
    """
    Reduce OFF's ``brands`` field to the one name a row can show.

    OFF stores it comma-separated and contributors are inconsistent about it — the same product may
    read ``"Coca Cola"``, ``"Coca-Cola,Coca Cola"``, or a distributor followed by a sub-brand. Only
    the first fits a suggestion row, and it is the one contributors put first. Whitespace-only and
    empty entries collapse to ``None`` so the client sees an absent brand rather than an empty
    string it would have to guard against.
    """
    if not brands:
        return None
    first = brands.split(",")[0].strip()
    return first or None


_QTY_MULTI_RE = re.compile(r'^\d+\s*[xX]\s*(\d+(?:[.,]\d+)?)\s*(g|kg|ml|cl|l)\b', re.IGNORECASE)
_QTY_SINGLE_RE = re.compile(r'^(\d+(?:[.,]\d+)?)\s*(g|kg|ml|cl|l)\b', re.IGNORECASE)


# One digit, a mark, three digits: "1.000 g" is 1000 g, but "2.686 g" may be a sachet.
_QTY_THREE_DIGITS_RE = re.compile(r'^(\d)[.,](\d{3})\s*(?:g|ml|cl)\b', re.IGNORECASE)


def _resolve_thousands(quantity: str, serving: float | None) -> str | None:
    """`quantity` without its thousands separator, or None when its size cannot be told.

    Only a single digit before the mark is ambiguous: in the export, longer numbers ("340.194 g",
    "200,000 g") are decimals. A serving that fits in the decimal reading confirms it. Otherwise
    "1.000 g" is 1000 g, and "0,230g" is unknown: mostly 0.230 kg typed with the wrong unit, but
    also a real 0.230 g of saffron.
    """
    m = _QTY_THREE_DIGITS_RE.match(quantity)
    if not m:
        return quantity
    units, decimals = m.groups()
    serving = _f(serving)
    if serving is not None and 0 < serving <= float(f"{units}.{decimals}"):
        return quantity
    return None if units == "0" else units + quantity[2:]


def _parse_package_quantity(quantity: str | None, serving: float | None = None) -> tuple[float, str] | None:
    """Parse OFF 'quantity' field → (value_in_native_unit, 'g'|'ml') or None.

    Multi-pack "6 x 125 g" → individual unit (125, 'g').
    Handles g, kg, ml, cl, l. Returns None if unparseable. `serving` helps to tell a thousands
    separator from a decimal mark.
    """
    quantity = _resolve_thousands(quantity.strip(), serving) if quantity else None
    if not quantity:
        return None
    m = _QTY_MULTI_RE.match(quantity) or _QTY_SINGLE_RE.match(quantity)
    if not m:
        return None
    val = float(m.group(1).replace(',', '.'))
    unit = m.group(2).lower()
    if unit == 'kg':
        return (val * 1000.0, 'g')
    if unit == 'cl':
        return (val * 10.0, 'ml')
    if unit == 'l':
        return (val * 1000.0, 'ml')
    return (val, unit)  # 'g' or 'ml'


_COUNT_BEFORE_RE = re.compile(r'^(\d+)\s*[xX]\s*\d')
# "40g x 3" but not "100 g x 3 g": what follows the count must not be another quantity.
_COUNT_AFTER_RE = re.compile(
    r'^\d+(?:[.,]\d+)?\s*(?:g|kg|ml|cl|l)\s*[x×*]\s*(\d+)(?![\d.,]|\s*(?:g|kg|ml|cl|l)\b)',
    re.IGNORECASE,
)

# Servings and converted packs carry float noise (465.00000000000006, 2.01 kg = 2009.9999999999998).
_SERVING_DECIMALS = 6


def _units_in_pack(quantity: str) -> int:
    """How many units `quantity` declares: 6 for "6 x 125 g" or "125 g x 6", 1 for "125 g"."""
    m = _COUNT_BEFORE_RE.match(quantity.strip()) or _COUNT_AFTER_RE.match(quantity.strip())
    return int(m.group(1)) if m else 1


def _plausible_serving(serving: float | None, unit_size: float | None, quantity: str | None) -> float | None:
    """The manufacturer's serving, or None when it is absent or larger than the whole pack.

    OFF contributors enter the serving and the pack separately, so a serving the whole pack (all
    units of a multipack) cannot hold reveals an error in one of the two. The numbers are compared
    as they are: the export gives no unit for the serving, so a difference of unit is never known.
    A pack whose size is not known contradicts nothing: `unit_size` None, a count of 0, or a sum
    ("450g + 50g"), of which only the first part is read.
    """
    serving = round(_f(serving) or 0.0, _SERVING_DECIMALS)
    if serving <= 0:
        return None
    if not unit_size or not quantity or "+" in quantity:
        return serving
    whole_pack = round(unit_size * _units_in_pack(quantity), _SERVING_DECIMALS)
    return None if 0 < whole_pack < serving else serving


def _compute_default_portion(qty: float, max_qty: float = 400.0) -> float:
    """Halve qty until ≤ max_qty, return rounded result (a pack under 0.5 g keeps its weight)."""
    portion = qty
    while portion > max_qty:
        portion /= 2.0
    return round(portion) or portion


# Elasticsearch's built-in analyzer of each language it knows. The languages of the index come
# from the data (see _label_languages); one missing here is analysed without language rules.
_ANALYZERS = {
    "ar": "arabic", "bg": "bulgarian", "bn": "bengali", "ca": "catalan", "cs": "czech",
    "da": "danish", "de": "german", "el": "greek", "en": "english", "es": "spanish",
    "et": "estonian", "eu": "basque", "fa": "persian", "fi": "finnish", "fr": "french",
    "ga": "irish", "gl": "galician", "hi": "hindi", "hu": "hungarian", "hy": "armenian",
    "id": "indonesian", "it": "italian", "lt": "lithuanian", "lv": "latvian", "nl": "dutch",
    "no": "norwegian", "pt": "portuguese", "ro": "romanian", "ru": "russian", "sv": "swedish",
    "th": "thai", "tr": "turkish",
}
_NEUTRAL_ANALYZER = "standard"

# The languages of Open Food Facts names, in the index whatever Knowledge holds.
_PRODUCT_LANGUAGES = frozenset({"en", "fr"})

_MAPPING: dict[str, Any] = {
    "settings": {"number_of_shards": 1, "number_of_replicas": 0},
    "mappings": {
        "properties": {
            "product_id":        {"type": "keyword"},
            "product_type":      {"type": "keyword"},
            "image_url":         {"type": "keyword", "index": False},
            # Display-only, like image_url: the client shows it to tell two identically-named
            # products apart. Never searched, so it stays out of the inverted index.
            "brand":             {"type": "keyword", "index": False},
            "food_group":        {"type": "keyword"},
            "boost":             {"type": "float"},
            "has_training_data": {"type": "boolean"},
            "typical_state":          {"type": "keyword"},
            "portion_measured_state": {"type": "keyword"},
            "can_eat_raw":       {"type": "boolean"},
            "can_eat_cooked":    {"type": "boolean"},
            "yield_factors":     {"type": "object", "dynamic": True},
            "density_g_ml":      {"type": "float"},
            "portion_g":         {"type": "float"},
            "states": {
                "type": "object",
                "properties": {
                    "raw":       {"type": "object", "properties": {"portion_g": {"type": "float"}, "density_g_ml": {"type": "float"}}},
                    "cooked":    {"type": "object", "properties": {"portion_g": {"type": "float"}, "density_g_ml": {"type": "float"}}},
                    "processed": {"type": "object", "properties": {"portion_g": {"type": "float"}, "density_g_ml": {"type": "float"}}},
                },
            },
            "serving_unit_types": {"type": "keyword"},
            # {unit: volume in ml}, read with the document and never queried.
            "serving_unit_volumes_ml": {"type": "object", "enabled": False},
            "display_unit":       {"type": "keyword"},
            "serving_mode":       {"type": "keyword"},
            # Nested, like "labels" below, so a new language needs no mapping change — see
            # _build_unit_labels. Never searched, so text stays a plain keyword rather than an
            # analyzed field.
            "unit_labels": {
                "type": "nested",
                "properties": {
                    "lang": {"type": "keyword"},
                    "text": {"type": "keyword"},
                },
            },
            # Percentage by volume, for display. The grams are the `alcohol_g` nutrient.
            "alcohol_vol_pct":    {"type": "float"},
            "package_size_ml":    {"type": "float"},
            "package_size_g":     {"type": "float"},
            "serving_size_g":     {"type": "float"},
            # Recipe components — stored in _source only, never queried.
            "components":         {"type": "object", "enabled": False},
            **{col: {"type": "float"} for col in NUTRIENT_COLUMNS},
            "labels": {
                "type": "nested",
                "properties": {
                    "lang":       {"type": "keyword"},
                    # name, plural or alias
                    "kind":       {"type": "keyword", "index": False},
                    # Shown, never searched.
                    "text":       {"type": "keyword", "index": False, "doc_values": False},
                    # `analyzed.<lang>`, one field per language: added by _index_body.
                    # `normalized` is the same in every language, whatever the analyzers do.
                    "normalized": {
                        "type": "text",
                        "analyzer": "standard",
                        "fields": {"keyword": {"type": "keyword"}},
                    },
                },
            },
        }
    },
}


def _label_languages(*catalogues: dict[str, dict[str, Any]]) -> set[str]:
    """Every language a label of the index is written in."""
    return _PRODUCT_LANGUAGES.union(
        *(entity.get("names") or {} for catalogue in catalogues for entity in catalogue.values())
    )


def _index_body(languages: set[str]) -> dict[str, Any]:
    """The index definition, with one analysed label field per language."""
    properties = _MAPPING["mappings"]["properties"]
    labels = properties["labels"]
    analyzed = {
        "type": "object",
        "properties": {
            lang: {"type": "text", "analyzer": _ANALYZERS.get(lang, _NEUTRAL_ANALYZER)}
            for lang in sorted(languages)
        },
    }
    return {
        **_MAPPING,
        "mappings": {
            # Searched, never read back: `text` already holds the same words.
            "_source": {"excludes": ["labels.analyzed"]},
            "properties": {
                **properties,
                "labels": {**labels, "properties": {**labels["properties"], "analyzed": analyzed}},
            },
        },
    }


def _require_names(*catalogues: dict[str, dict[str, Any]]) -> None:
    """Stop when Redis still holds the layout before the `names` block.

    Each label would silently fall back to the ingredient id, and nothing would be found by name.
    """
    unnamed = [slug for catalogue in catalogues for slug, entity in catalogue.items() if not entity.get("names")]
    if unnamed:
        raise RuntimeError(
            f"{len(unnamed)} foods have no `names` in Redis (e.g. {', '.join(sorted(unnamed)[:3])}): "
            "reload pocket-nutrition-community, which reads them from Knowledge."
        )


def _select_curated(
    ingredients: dict[str, dict[str, Any]], mapped: set[str]
) -> dict[str, dict[str, Any]]:
    """Keep the ingredients a food table describes, those that extend one, and the unavailable ones.

    Any other ingredient has no nutrient profile and is useless to callers. One Knowledge declares
    `unavailable` has none either, but it was searchable once: without its name in the index, the
    fuzzy match would answer another food.
    """
    return {
        slug: ing for slug, ing in ingredients.items()
        if slug in mapped or ing.get("extends") or ing.get("unavailable")
    }


def _answerable_profile(profile: dict | None) -> dict[str, float | None]:
    """The nutrient profile an ingredient document carries: nothing unless it has an energy.

    A mapped ingredient can have nothing to answer with: its rows are all cooked, or they give a
    few nutrients and no energy (Ciqual samples from Martinique, McCance spices). Such a profile
    was served as 0 kcal. The ingredient stays in the index without a profile: the
    API then finds its name and reports it unavailable. Out of the index, the name would fall to
    the fuzzy match and answer as another food ("snap pea" as "ginger snap").
    """
    if _f((profile or {}).get("energy_kcal")) is None:
        return {}
    return {key: _f(value) for key, value in profile.items()}


def _ingredient_alcohol_vol_pct(profile: dict, states: dict[str, dict]) -> float | None:
    """Alcohol by volume of a Knowledge ingredient, from its grams per 100 g and its density.

    The density is the one of the food the profile describes, before cooking: raw, else as sold.
    None without an alcohol value or a density: no density is invented.
    """
    alcohol_g = _f(profile.get("alcohol_g"))
    density = next(
        (d for state in ("raw", "processed") if (d := (states.get(state) or {}).get("density_g_ml")) is not None),
        None,
    )
    if alcohol_g is None or density is None:
        return None
    return round(alcohol_g * density / _ETHANOL_G_PER_ML, 2)


def _label(lang: str, text: str, kind: str) -> dict[str, Any]:
    return {
        "lang": lang,
        "kind": kind,
        "text": text,
        "normalized": slugify(text).replace("_", " "),
        "analyzed": {lang: text},
    }


def _build_labels(entity: dict[str, Any], fallback_id: str) -> list[dict[str, Any]]:
    """Build the nested multilingual labels array from the `names` block.

    In each language the name comes first: the API shows the first label of a language.
    """
    labels = [
        _label(lang, text, kind)
        for lang, entry in (entity.get("names") or {}).items()
        for kind, texts in (
            ("name", [entry.get("name")]),
            ("plural", [entry.get("plural")]),
            ("alias", entry.get("aliases") or []),
        )
        for text in texts
        if text
    ]
    return labels or [_label("fr", fallback_id.replace("_", " "), "name")]


def _build_unit_labels(entity: dict[str, Any]) -> list[dict[str, str]]:
    """Build the nested multilingual unit-label array from the `names` block."""
    return [
        {"lang": lang, "text": entry["unit_label"]}
        for lang, entry in (entity.get("names") or {}).items()
        if entry.get("unit_label")
    ]


def _serving_unit_volumes(
    slug: str, ingredient: dict[str, Any], unit_volumes: dict[str, float]
) -> dict[str, float]:
    """The volume in ml of each serving unit of the ingredient, from Knowledge."""
    units = ingredient.get("serving_unit_types") or []
    unknown = [unit for unit in units if unit not in unit_volumes]
    if unknown:
        log.warning("'%s' has serving units without a volume in Knowledge: %s", slug, unknown)
    return {unit: unit_volumes[unit] for unit in units if unit in unit_volumes}


def _build_document(
    slug: str,
    ingredient: dict[str, Any],
    trained_set: set[str],
    yield_factors: dict[str, float] | None = None,
    unit_volumes: dict[str, float] | None = None,
) -> dict[str, Any]:
    labels = _build_labels(ingredient, slug)
    states: dict[str, dict] = {
        k: v for k, v in (ingredient.get("states") or {}).items()
        if isinstance(v, dict)
    }
    _portion_state = next(
        (k for k, v in states.items() if v.get("portion_g") is not None),
        next(iter(states), "raw"),
    )
    _state_meta = states.get(_portion_state) or {}
    _portion_g = _state_meta.get("portion_g")
    _density_g_ml = next(
        (v.get("density_g_ml") for v in states.values() if v.get("density_g_ml") is not None),
        None,
    )

    return {
        "_id":               slug,
        "product_id":        slug,
        "product_type":      "ingredient",
        "food_group":        ingredient.get("food_group") or "other",
        "boost":             1.0,
        "has_training_data": slug in trained_set,
        "typical_state":          ingredient.get("typical_state"),
        "portion_measured_state": _portion_state,
        "can_eat_raw":       ingredient.get("can_eat_raw"),
        "can_eat_cooked":    ingredient.get("can_eat_cooked"),
        "density_g_ml":      _density_g_ml,
        "portion_g":         _portion_g,
        "serving_unit_types": ingredient.get("serving_unit_types") or [],
        "serving_unit_volumes_ml": _serving_unit_volumes(slug, ingredient, unit_volumes or {}),
        "display_unit":       ingredient.get("display_unit"),
        "serving_mode":       ingredient.get("serving_mode"),
        "unit_labels":        _build_unit_labels(ingredient),
        "yield_factors":     yield_factors or {},
        "states":            {k: {kk: vv for kk, vv in v.items() if vv is not None} for k, v in states.items() if isinstance(v, dict)},
        "labels":            labels,
    }


def _build_recipe_document(
    recipe_id: str,
    recipe: dict[str, Any],
    curated_slugs: set[str],
) -> dict[str, Any] | None:
    """Build a recipe search document, or None if any component is not indexed.

    A recipe referencing a non-curated ingredient would hand the API a dangling
    component id, so the whole recipe is skipped (with a warning) instead.
    """
    components = recipe.get("components") or []
    missing = [c["ingredient_id"] for c in components if c.get("ingredient_id") not in curated_slugs]
    if missing or not components:
        log.warning(
            "Skipping recipe '%s' — components not in curated catalogue: %s",
            recipe_id, missing or "(no components)",
        )
        return None

    return {
        "_id":          f"recipe:{recipe_id}",
        # Prefixed like OFF products ("off:{code}") so a recipe never collides
        # with a same-named ingredient (e.g. couscous) in dedup or profile lookup.
        "product_id":   f"recipe:{recipe_id}",
        "product_type": "recipe",
        "food_group":   "other",
        # Recipes outrank same-label ingredients (e.g. 'raclette' the recipe vs
        # raclette_cheese whose name_fr is also 'raclette').
        "boost":        1.5,
        "has_training_data": False,
        "labels":       _build_labels(recipe, recipe_id),
        "components": [
            {
                "ingredient_id":  c["ingredient_id"],
                "weight_g":       float(c["weight_g"]),
                "cooking_method": c["cooking_method"],
            }
            for c in components
        ],
    }


def _build_off_document(row: dict[str, Any]) -> dict[str, Any]:
    labels = [
        _label(lang, row[column], "name")
        for lang, column in (("fr", "product_name_fr"), ("en", "product_name"))
        if row.get(column)
    ] or [_label("fr", str(row["code"]), "name")]
    sodium_g = _f(row.get("sodium_100g"))
    alcohol_vol_pct = _f(row.get("alcohol_vol_pct"))
    _parsed = _parse_package_quantity(row.get("quantity"), row.get("serving_quantity"))
    _parsed_qty, _display_unit = _parsed if _parsed is not None else (None, None)
    # A pack of 0 means that nobody knows its size.
    _entity_qty: float | None = _f(_parsed_qty) or None
    _portion_g = _compute_default_portion(_entity_qty) if _entity_qty is not None else None
    # OFF's own normalized per-serving amount: no unit parsing needed, unlike `quantity`. This is
    # what gives a pizza or tart a real "1 part" shortcut: package_size_g is the whole product, but
    # a multi-slice product's usable portion is the slice, not the box.
    _serving_g = _plausible_serving(row.get("serving_quantity"), _entity_qty, row.get("quantity"))
    return {
        "_id":               f"off:{row['code']}",
        "product_id":        f"off:{row['code']}",
        "product_type":      "off_product",
        "food_group":        "other",
        "boost":             0.5,
        "has_training_data": False,
        "typical_state":          None,
        "portion_measured_state": None,
        "can_eat_raw":       None,
        "can_eat_cooked":    None,
        "density_g_ml":      None,
        "portion_g":         _portion_g,
        "serving_unit_types": [],
        "display_unit":       _display_unit,
        "package_size_ml":   _entity_qty if _display_unit == 'ml' else None,
        "package_size_g":    _entity_qty if _display_unit == 'g' else None,
        "serving_size_g":    _serving_g,
        "labels":            labels,
        "image_url":         row.get("image_front_url") or None,
        "brand":             _first_brand(row.get("brand")),
        "energy_kcal":       _f(row.get("energy_kcal_100g")),
        "protein_g":         _f(row.get("proteins_100g")),
        "fat_g":             _f(row.get("fat_100g")),
        "carbohydrates_g":   _f(row.get("carbohydrates_100g")),
        "sugars_g":          _f(row.get("sugars_100g")),
        "fiber_g":           _f(row.get("fiber_100g")),
        "sodium_mg":         _f(round(sodium_g * 1000, 4)) if sodium_g is not None else None,
        "alcohol_g":         round(alcohol_vol_pct * _ETHANOL_G_PER_ML, 4) if alcohol_vol_pct is not None else None,
        "alcohol_vol_pct":   alcohol_vol_pct,
    }


def _stream_off_products_from_db() -> Iterator[dict[str, Any]]:
    """Stream OFF product documents one chunk at a time to avoid OOM on large tables."""
    session = SessionLocal()
    last_code = ""
    count = 0
    try:
        while _OFF_MAX_PRODUCTS is None or count < _OFF_MAX_PRODUCTS:
            remaining = None if _OFF_MAX_PRODUCTS is None else _OFF_MAX_PRODUCTS - count
            chunk_size = _OFF_CHUNK_SIZE if remaining is None else min(_OFF_CHUNK_SIZE, remaining)
            rows = session.execute(
                text("""
                    SELECT code, product_name, product_name_fr, quantity, serving_quantity,
                           image_front_url, brand,
                           energy_kcal_100g, proteins_100g, fat_100g, carbohydrates_100g,
                           sugars_100g, fiber_100g, sodium_100g, alcohol_vol_pct
                    FROM off_products
                    WHERE (product_name IS NOT NULL OR product_name_fr IS NOT NULL)
                      AND code > :last_code
                    ORDER BY code
                    LIMIT :lim
                """),
                {"lim": chunk_size, "last_code": last_code},
            ).mappings().all()
            if not rows:
                break
            for row in rows:
                if _OFF_MAX_PRODUCTS is not None and count >= _OFF_MAX_PRODUCTS:
                    return
                yield _build_off_document(dict(row))
                count += 1
                if count % 100_000 == 0:
                    log.info("Streamed %d OFF products so far...", count)
            last_code = rows[-1]["code"]
            if (_OFF_MAX_PRODUCTS is not None and count >= _OFF_MAX_PRODUCTS) or len(rows) < chunk_size:
                break
    finally:
        session.close()
        log.info("Finished streaming %d OFF products", count)


def _model_yields() -> dict[str, dict[str, float]] | None:
    """The yields of the last model built, so that a run of this step alone serves the same."""
    import joblib

    from pipeline.train import MODEL_OUTPUT_PATH

    if not MODEL_OUTPUT_PATH.exists():
        return None
    artifact = joblib.load(MODEL_OUTPUT_PATH)
    return artifact.get("published_yields") or artifact.get("yield_factors")


@contextmanager
def _dropped_on_failure(es: Elasticsearch, index: str) -> Iterator[None]:
    """Delete the index being built when the build fails, then let the failure through.

    An index left without its shard (a full disk refuses it) turns the whole cluster red: the
    health probe of Elasticsearch then fails and the search of the live index goes down with it.
    """
    try:
        yield
    except BaseException:
        try:
            es.indices.delete(index=index, ignore_unavailable=True)
            log.warning("Deleted the unfinished index '%s'", index)
        except Exception:
            log.exception("Could not delete the unfinished index '%s': delete it by hand", index)
        raise


def run(
    profiles: dict[str, dict] | None = None,
    yields: dict[str, dict[str, float]] | None = None,
    export_dir: Path | None = None,
) -> None:
    """Rebuild the search index.

    `profiles` (raw profile per ingredient) and `yields` come from the model step when the whole
    pipeline runs: the index and the model then say the same thing. A run of this step alone
    reads the profiles again and takes the yields of the last model, or Knowledge's when there
    is no model yet.

    `export_dir` receives the index as files, without Open Food Facts (see index_export). Only the
    whole pipeline gives it: a run of this step alone may be newer than the model next to the files.
    """
    import time
    es = Elasticsearch(ES_URL, request_timeout=ES_TIMEOUT)

    # Read first: the languages of the catalogue decide the fields of the index.
    ingredients = fetch_ingredients()
    if not ingredients:
        raise RuntimeError(
            "No ingredients found in Redis — ensure pocket-nutrition-community is loaded "
            "(Reload button in UI or POST /admin/reload)."
        )
    recipes = fetch_recipes()
    _require_names(ingredients, recipes)
    index_body = _index_body(_label_languages(ingredients, recipes))

    # First run: product_search may be a physical index (not yet an alias). Delete it
    # so the alias can be created in its place after the new index is populated.
    if es.indices.exists(index=ALIAS_NAME) and not es.indices.exists_alias(name=ALIAS_NAME):
        es.indices.delete(index=ALIAS_NAME)
        log.info("Deleted legacy physical index '%s' (replacing with alias)", ALIAS_NAME)

    # Create a versioned index — the old one remains live while we populate the new one.
    new_index = f"{INDEX_BASE}_{int(time.time())}"
    try:
        # wait_for_active_shards=0: return immediately after the cluster state update;
        # don't block waiting for the shard to be written to disk (NFS can be slow).
        es.indices.create(index=new_index, body=index_body, wait_for_active_shards=0)
    except Exception as exc:
        if "resource_already_exists_exception" in str(exc):
            log.warning("Index '%s' already exists (race) — deleting and retrying", new_index)
            es.indices.delete(index=new_index)
            es.indices.create(index=new_index, body=index_body, wait_for_active_shards=0)
        else:
            raise
    with _dropped_on_failure(es, new_index):
        log.info("Created index '%s', waiting for primary shard to become active", new_index)
        # Poll until the primary shard is active (green). Separate from create so NFS
        # latency on shard initialisation doesn't block the HTTP request.
        es.cluster.health(
            index=new_index,
            wait_for_status="green",
            timeout=f"{ES_TIMEOUT}s",
            request_timeout=ES_TIMEOUT + 5,
        )
        log.info("Index '%s' is green", new_index)

        unit_volumes = fetch_unit_volumes()
        if not unit_volumes:
            raise RuntimeError(
                "No unit volumes found in Redis (knowledge:unit_types) — reload pocket-nutrition-community, "
                "which reads them from Knowledge's serving_unit_types.yaml."
            )

        # Fetch mappings + relationships once and reuse for both the curation filter and trained_set.
        mapped = {m["canonical_ingredient_id"] for m in fetch_mappings() if not is_weight_only(m)}
        relationships = fetch_relationships()
        # trained_set: ingredients with both a mapping and a cooking_relationship (mirrors
        # the join condition in transform.py Step 1). Used only for the has_training_data flag.
        related = {r["raw_id"] for r in relationships}
        trained_set = {
            slug for slug, ing in ingredients.items()
            if (slug in mapped and slug in related) or (parent_of(ing) in mapped and parent_of(ing) in related)
        }
        log.info("%d ingredients are model-ready (have mapping + cooking_relationship)", len(trained_set))

        curated = _select_curated(ingredients, mapped)
        skipped = len(ingredients) - len(curated)
        if skipped:
            log.info("Skipped %d non-curated ingredients (no source mapping, no parent)", skipped)
        log.info("Indexing %d curated ingredients", len(curated))

        yield_lookup = yields or _model_yields()
        if yield_lookup is None:
            log.warning("No model artifact found: the index serves Knowledge's yields only")
            yield_lookup = knowledge_yields(relationships, ingredients)

        nutrient_lookup = profiles if profiles is not None else build_nutrient_lookup()
        profiles = {slug: _answerable_profile(nutrient_lookup.get(slug)) for slug in curated}
        docs = [
            {
                **_build_document(slug, ing, trained_set, yield_lookup.get(slug), unit_volumes),
                **profiles[slug],
                "alcohol_vol_pct": _ingredient_alcohol_vol_pct(profiles[slug], ing.get("states") or {}),
            }
            for slug, ing in curated.items()
        ]
        answerable = {slug for slug, profile in profiles.items() if profile}
        log.info(
            "Built %d ingredient documents, %d without a profile (no energy to answer with)",
            len(docs), len(docs) - len(answerable),
        )

        # A recipe is the sum of its components: one without a profile would count for nothing.
        curated_slugs = answerable
        recipe_docs = [
            doc
            for recipe_id, recipe in recipes.items()
            if (doc := _build_recipe_document(recipe_id, recipe, curated_slugs)) is not None
        ]
        log.info("Built %d recipe documents", len(recipe_docs))

        def _all_documents() -> Iterator[dict[str, Any]]:
            for doc in docs:
                yield {"_index": new_index, **doc}
            for doc in recipe_docs:
                yield {"_index": new_index, **doc}
            for doc in _stream_off_products_from_db():
                yield {"_index": new_index, **doc}

        log.info("Indexing ingredient documents + streaming OFF products into '%s'", new_index)
        successes = 0
        errors: list[Any] = []
        for ok, info in helpers.parallel_bulk(
            es,
            _all_documents(),
            raise_on_error=False,
            raise_on_exception=False,
        ):
            if ok:
                successes += 1
            else:
                errors.append(info)

        if errors:
            log.error("%d documents failed to index", len(errors))
            for sample in errors[:10]:
                log.error("  sample error: %s", sample)
        log.info("Indexed %d documents into '%s'", successes, new_index)
        es.indices.refresh(index=new_index)

        # Atomic alias swap: find current target, remove + add in one request.
        old_index = None
        if es.indices.exists_alias(name=ALIAS_NAME):
            old_index = next(iter(es.indices.get_alias(name=ALIAS_NAME)))

        actions: list[dict[str, Any]] = []
        if old_index:
            actions.append({"remove": {"index": old_index, "alias": ALIAS_NAME}})
        actions.append({"add": {"index": new_index, "alias": ALIAS_NAME}})
        es.indices.update_aliases(body={"actions": actions})
        log.info("Alias '%s' → '%s'", ALIAS_NAME, new_index)

    if old_index:
        es.indices.delete(index=old_index)
        log.info("Deleted old index '%s'", old_index)

    if export_dir is not None:
        write_export(export_dir, index_body, [*docs, *recipe_docs])

    log.info("Done")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run()
