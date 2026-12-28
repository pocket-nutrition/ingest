"""Build ingredient nutrient profiles from Redis source_mappings + raw PG tables.

The resulting dict (ingredient_id → nutrients) is consumed by index_search.py,
which embeds nutrients directly into the product_search Elasticsearch index.
The intermediate ingredient_profiles ES index has been removed.
"""
from __future__ import annotations

import logging
import math
from typing import NamedTuple

from sqlalchemy import text

from pipeline.db import NUTRIENT_COLUMNS, SessionLocal
from pipeline.inheritance import with_inherited_profiles
from pipeline.knowledge_store import fetch_ingredients, fetch_mappings
from pipeline.utils import is_weight_only

log = logging.getLogger(__name__)

_CIQUAL_REMAP: dict[str, str] = {"proteins_g": "protein_g"}
_MCCANCE_REMAP: dict[str, str] = {"carbohydrate_g": "carbohydrates_g", "fibre_g": "fiber_g"}
_USDA_COLS: frozenset[str] = frozenset({
    "energy_kcal", "protein_g", "fat_g", "carbohydrates_g", "fiber_g",
    "sodium_mg", "calcium_mg", "iron_mg", "magnesium_mg", "phosphorus_mg",
    "potassium_mg", "zinc_mg", "vitamin_c_mg", "vitamin_d_ug", "vitamin_a_ug",
    "vitamin_b6_mg", "vitamin_b12_ug", "niacin_mg",
    "saturated_fat_g", "monounsaturated_fat_g", "polyunsaturated_fat_g", "cholesterol_mg", "alcohol_g",
})

# Lower value = preferred source
_SOURCE_PRIORITY: dict[str, int] = {
    "ciqual": 0,
    "mccance": 1,
    "usda_foundation": 2,
    "usda_sr": 4,
    "bls": 5,
    "nevo": 6,
    "matvaretabellen": 6,
    "livsmedelsverket": 6,
    "frida": 6,
    "fineli": 6,
    "isgem": 6,
    "crea": 6,
}

# National tables read from the EFSA EU Food Composition Database snapshot (efsa_fcdb_foods,
# one `dataset` per table). Ciqual is in that snapshot too but keeps its own table and fetcher.
_EFSA_FCDB_SOURCES: tuple[str, ...] = (
    "nevo", "matvaretabellen", "livsmedelsverket", "frida", "fineli", "isgem", "crea",
)

# The tables that publish alcohol, checked on their files. USDA Foundation does not:
# none of its foods lists the nutrient. A table outside this list is left out of the alcohol
# median whatever its rows hold, so that missing information never counts as zero.
_ALCOHOL_SOURCES: frozenset[str] = frozenset(
    {"ciqual", "mccance", "usda_sr", "bls", *_EFSA_FCDB_SOURCES}
)


def _row_to_nutrients(row: dict, remap: dict[str, str], available: frozenset[str] | None = None) -> dict:
    reverse = {v: k for k, v in remap.items()}
    nutrients: dict = {}
    for col in NUTRIENT_COLUMNS:
        src_col = reverse.get(col, col)
        if available is not None and src_col not in available:
            nutrients[col] = None
        else:
            nutrients[col] = row.get(src_col)
    return nutrients


def _fetch_ciqual(session, source_id: str) -> dict | None:
    row = session.execute(
        text("SELECT * FROM ciqual_foods WHERE alim_code = :code"),
        {"code": int(source_id)},
    ).mappings().first()
    return None if row is None else _row_to_nutrients(dict(row), _CIQUAL_REMAP)


def _fetch_mccance(session, source_id: str) -> dict | None:
    row = session.execute(
        text("SELECT * FROM mccance_foods WHERE food_code = :code"),
        {"code": source_id},
    ).mappings().first()
    return None if row is None else _row_to_nutrients(dict(row), _MCCANCE_REMAP)


def _fetch_usda_foundation(session, source_id: str) -> dict | None:
    row = session.execute(
        text("SELECT * FROM usda_foundation_foods WHERE fdc_id = :fdc_id"),
        {"fdc_id": int(source_id)},
    ).mappings().first()
    return None if row is None else _row_to_nutrients(dict(row), {}, available=_USDA_COLS)


def _fetch_usda_sr(session, source_id: str) -> dict | None:
    row = session.execute(
        text("SELECT * FROM usda_sr_foods WHERE fdc_id = :fdc_id"),
        {"fdc_id": int(source_id)},
    ).mappings().first()
    return None if row is None else _row_to_nutrients(dict(row), {}, available=_USDA_COLS)


def _fetch_bls(session, source_id: str) -> dict | None:
    # bls_foods uses the McCance column names (carbohydrate_g, fibre_g) and carries every
    # NUTRIENT_COLUMNS nutrient, so the McCance remap applies as is.
    row = session.execute(
        text("SELECT * FROM bls_foods WHERE bls_code = :code"),
        {"code": source_id},
    ).mappings().first()
    return None if row is None else _row_to_nutrients(dict(row), _MCCANCE_REMAP)


def _efsa_fcdb_fetcher(dataset: str):
    """Fetcher of one national table of the EFSA snapshot."""
    def fetch(session, source_id: str) -> dict | None:
        # efsa_fcdb_foods carries the bls_foods column names, so the McCance remap applies.
        # A nutrient the table does not publish is null (Frida has no energy) and is left out
        # of the median by _confidence_weighted_median.
        row = session.execute(
            text("SELECT * FROM efsa_fcdb_foods WHERE dataset = :dataset AND food_code = :code"),
            {"dataset": dataset, "code": source_id},
        ).mappings().first()
        return None if row is None else _row_to_nutrients(dict(row), _MCCANCE_REMAP)
    return fetch


_SOURCE_FETCHERS = {
    **{dataset: _efsa_fcdb_fetcher(dataset) for dataset in _EFSA_FCDB_SOURCES},
    "ciqual": _fetch_ciqual,
    "mccance": _fetch_mccance,
    "usda_foundation": _fetch_usda_foundation,
    "usda_sr": _fetch_usda_sr,
    "bls": _fetch_bls,
}


def _sort_key(m: dict) -> tuple[int, int]:
    source = m.get("source", "")
    label = m.get("label")
    return (_SOURCE_PRIORITY.get(source, 99), 0 if label is None else 1)


def _confidence_weighted_median(candidates: list[tuple[dict, float]]) -> dict:
    """Merge multiple nutrient dicts into one using confidence-weighted median per column.

    Each candidate is (nutrients_dict, confidence_weight). For each nutrient column,
    collects non-None/non-NaN values, sorts them, then picks the weighted median
    (smallest value whose cumulative weight reaches >= 50% of total weight).
    Columns with no valid value across all candidates are omitted from the result.
    """
    all_cols: set[str] = set()
    for nutrients, _ in candidates:
        all_cols.update(nutrients.keys())

    result: dict = {}
    for col in all_cols:
        pairs: list[tuple[float, float]] = []
        for nutrients, weight in candidates:
            v = nutrients.get(col)
            if v is None or (isinstance(v, float) and math.isnan(v)):
                continue
            pairs.append((float(v), weight))

        if not pairs:
            continue

        pairs.sort(key=lambda x: x[0])
        total_w = sum(w for _, w in pairs)
        cumulative = 0.0
        for val, w in pairs:
            cumulative += w
            if cumulative >= total_w / 2:
                result[col] = round(val, 4)
                break

    return result


# Mapping states that describe an ingredient before cooking, in order of preference. "dry" is the
# uncooked, as-sold state of shelf-stable foods (rolled oats, pasta, lentils, spices) and is used
# only when no raw mapping exists, so a fresh ingredient never blends with its dried form.
_BASE_STATE_METHODS = ("raw", "dry")


# USDA publishes carbohydrate "by difference": what is left of 100 g once water, protein, fat,
# ash and alcohol are removed, so fibre is inside. Ciqual, BLS, McCance and the national tables
# of the EFSA snapshot publish available carbohydrate, with fibre apart. Profiles follow the
# European convention, so a USDA value has its fibre taken out before the median.
_TOTAL_CARBOHYDRATE_SOURCES = frozenset({"usda_foundation", "usda_sr"})

# Food groups without fibre: a USDA row of these foods often has no fibre value at all, and its
# carbohydrate (lactose, glycogen) is already the available one.
_FIBRE_FREE_FOOD_GROUPS = frozenset({"meat", "fish", "shellfish", "egg", "dairy", "fat"})


# Where a USDA row's total carbohydrate waits when it could not be converted: the last resort of
# an ingredient no row describes with available carbohydrate. Never part of a profile.
_TOTAL_CARBOHYDRATE_KEY = "_carbohydrates_total_g"


def _is_missing(value: object) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def _with_available_carbohydrate(nutrients: dict, fibre_free: bool) -> dict:
    """A copy of a USDA row whose carbohydrate is the available one (total minus fibre).

    Without a fibre value the conversion is impossible: the carbohydrate is left out of the
    median (None) instead of entering it with the fibre still inside, unless it is zero or the
    food has no fibre. The total is kept aside for _with_carbohydrate_fallback.
    """
    carbohydrate = nutrients.get("carbohydrates_g")
    if _is_missing(carbohydrate):
        return nutrients
    fibre = nutrients.get("fiber_g")
    if _is_missing(fibre):
        if fibre_free or float(carbohydrate) == 0.0:
            return nutrients
        return {**nutrients, "carbohydrates_g": None, _TOTAL_CARBOHYDRATE_KEY: float(carbohydrate)}
    return {**nutrients, "carbohydrates_g": round(max(0.0, float(carbohydrate) - float(fibre)), 4)}


def _with_carbohydrate_fallback(profile: dict) -> dict:
    """A profile without the kept-aside total; the total becomes its carbohydrate when it has none.

    An ingredient whose only rows are USDA ones without a fibre value would otherwise have no
    carbohydrate at all (black-eyed peas, sugar): the total, fibre included, is closer to the
    truth than nothing.
    """
    total = profile.get(_TOTAL_CARBOHYDRATE_KEY)
    rest = {key: value for key, value in profile.items() if key != _TOTAL_CARBOHYDRATE_KEY}
    if total is None or "carbohydrates_g" in rest:
        return rest
    return {**rest, "carbohydrates_g": total}


class StateRow(NamedTuple):
    """One mapped source row: the state it describes, its table, its nutrients per 100 g."""

    state: str
    source: str
    nutrients: dict
    confidence: float
    weight_only: bool = False  # fried in oil: says what the food weighs, not what it contains


def _state_rows(session, ing_mappings: list[dict], fibre_free: bool = False) -> list[StateRow]:
    """The source rows of an ingredient's mappings, each with the state it describes."""
    rows: list[StateRow] = []
    for m in ing_mappings:
        source = m.get("source", "")
        fetcher = _SOURCE_FETCHERS.get(source)
        if fetcher is None:
            continue
        nutrients = fetcher(session, str(m.get("source_id", "")))
        if nutrients is None:
            continue
        if source not in _ALCOHOL_SOURCES:
            nutrients = {**nutrients, "alcohol_g": None}
        if source in _TOTAL_CARBOHYDRATE_SOURCES:
            nutrients = _with_available_carbohydrate(nutrients, fibre_free)
        rows.append(StateRow(m.get("cooking_method") or "raw", source, nutrients, float(m.get("confidence") or 1.0),
                             is_weight_only(m)))
    return rows


def state_profile(rows: list[StateRow], state: str, source: str | None = None) -> dict | None:
    """Median profile of the rows in one state (of one table when `source` is given), or None."""
    candidates = [
        (row.nutrients, row.confidence)
        for row in rows
        if row.state == state and not row.weight_only and (source is None or row.source == source)
    ]
    if not candidates:
        return None
    return _with_carbohydrate_fallback(_confidence_weighted_median(candidates))


def weight_only_profile(rows: list[StateRow], state: str, source: str) -> dict:
    """Median of a table's rows that only count for the weight (vegetables fried in oil)."""
    return _confidence_weighted_median([
        (row.nutrients, row.confidence)
        for row in rows
        if row.weight_only and row.state == state and row.source == source
    ])


def base_profile(rows: list[StateRow], source: str | None = None) -> dict | None:
    """Profile of the food before cooking: raw rows, else dry ones."""
    for state in _BASE_STATE_METHODS:
        profile = state_profile(rows, state, source)
        if profile is not None:
            return profile
    return None


def load_rows_by_ingredient(
    mappings: list[dict] | None = None,
    ingredients: dict[str, dict] | None = None,
    session=None,
) -> dict[str, list[StateRow]]:
    """Every mapped source row, by ingredient: raw, dry and cooked ones alike.

    One read of the Redis mappings and of the PostgreSQL source tables, shared by the raw
    profiles (build_nutrient_lookup) and by the raw/cooked studies (pipeline.transform).
    Carbohydrate is the available one for every source (see _with_available_carbohydrate).
    The arguments replace Redis and PostgreSQL for a run on local files (pipeline.offline).
    """
    if mappings is None:
        mappings = fetch_mappings()
    if not mappings:
        log.warning("No source mappings found in Redis — nutrient lookup will be empty")
        return {}

    log.info("Building nutrient lookup from %d source mapping(s)", len(mappings))

    if ingredients is None:
        ingredients = fetch_ingredients()

    # A mapping can point at something that is not an ingredient: "_composite", where curators
    # file the dishes of a table, or an ingredient since removed. Those rows describe no food.
    by_ingredient: dict[str, list[dict]] = {}
    for m in mappings:
        if m["canonical_ingredient_id"] in ingredients:
            by_ingredient.setdefault(m["canonical_ingredient_id"], []).append(m)
    for ing_mappings in by_ingredient.values():
        ing_mappings.sort(key=_sort_key)

    session = session or SessionLocal()
    try:
        return {
            ingredient_id: _state_rows(
                session, ing_mappings,
                (ingredients.get(ingredient_id) or {}).get("food_group") in _FIBRE_FREE_FOOD_GROUPS,
            )
            for ingredient_id, ing_mappings in by_ingredient.items()
        }
    finally:
        session.close()


def profiles_of(rows_by_ingredient: dict[str, list[StateRow]]) -> dict[str, dict]:
    """ingredient_id → raw profile, for the ingredients that have a row before cooking."""
    result: dict[str, dict] = {}
    for ingredient_id, rows in rows_by_ingredient.items():
        profile = base_profile(rows)
        if profile is not None:
            result[ingredient_id] = profile
        else:
            log.debug("No raw nutrient data found for %s — skipping", ingredient_id)
    log.info(
        "Built nutrient lookup for %d ingredients (%d skipped — no source data)",
        len(result), len(rows_by_ingredient) - len(result),
    )
    return result


def build_nutrient_lookup() -> dict[str, dict]:
    """Return ingredient_id → {nutrient_col: value} from Redis mappings + PG source tables.

    Raw-state mappings are used; "dry" mappings are the fallback when an ingredient has no raw
    data (see _BASE_STATE_METHODS), and a food that extends another has its parent's. When several mappings of the chosen state exist, nutrient values are merged via confidence-weighted
    median. No Elasticsearch I/O — consumed by index_search.run() and embedded into product_search.
    """
    ingredients = fetch_ingredients()
    return with_inherited_profiles(profiles_of(load_rows_by_ingredient(ingredients=ingredients)), ingredients)


def sync_variants() -> None:
    """Compatibility shim — nutrients are now embedded into product_search by index_search.run()."""
    log.info("sync_variants: retired — nutrients embedded into product_search; no ingredient_profiles index created")
