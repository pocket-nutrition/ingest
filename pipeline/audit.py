"""What the studies rest on, printed by the offline run before a change of Knowledge is pushed.

Four lists to read: studies whose raw row comes from another table, cooked rows that copy another
row, (food group, method) cells that rest on one table alone, and foods that gain weight.
"""
from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import NamedTuple

from pipeline.catalogue import food_group_of
from pipeline.cooking import COOKING_METHODS, cook
from pipeline.transform import CookingData, Pair

log = logging.getLogger(__name__)

_COMPARED = (
    "energy_kcal", "water_g", "protein_g", "fat_g", "carbohydrates_g", "fiber_g", "calcium_mg", "iron_mg",
    "magnesium_mg", "potassium_mg", "phosphorus_mg", "zinc_mg", "sodium_mg", "vitamin_c_mg", "niacin_mg",
    "vitamin_b6_mg",
)
_MACROS = ("energy_kcal", "water_g", "protein_g", "fat_g", "carbohydrates_g")
_SAME = 0.01
_MIN_VALUES = 5
# Two tables that analysed their own samples agree on a value or two, not on half of them.
_COPIED_SHARE = 0.5
_LONE_TABLE = "bls"  # computed from raw rows and fixed factors, not measured
_WATERY_GROUPS = ("vegetable", "nut_seed")
# Dry nuts have 2 to 5 g of water to lose: a gain this small is the tables' rounding.
_ROUNDING = 1.02


class Copy(NamedTuple):
    pair: Pair
    source: str
    of: str      # "its raw row" or the table whose cooked row it repeats
    same: int
    values: int


def _measured(data: CookingData, pair: Pair) -> bool:
    return pair[1] in data.yields.get(pair[0], {})


def _same_values(one: dict, other: dict) -> tuple[int, int]:
    pairs = [(one[c], other[c]) for c in _COMPARED if one.get(c) and other.get(c)]
    return sum(math.isclose(a, b, rel_tol=_SAME) for a, b in pairs), len(pairs)


def _is_copy(same: int, values: int) -> bool:
    return values >= _MIN_VALUES and same / values >= _COPIED_SHARE


def borrowed_raw(data: CookingData) -> list[tuple[Pair, str, float]]:
    """(pair, table, deduced yield) of the studies that compare a cooked row with other tables' raw rows."""
    return [
        (pair, study.source, study.yield_factor)
        for pair, studies in sorted(data.studies.items()) for study in studies if not study.own_raw
    ]


def copied_rows(data: CookingData) -> list[Copy]:
    """Cooked rows that repeat their own raw row, or the cooked row of another table."""
    found = []
    for pair, studies in sorted(data.studies.items()):
        for i, study in enumerate(studies):
            macros = [(study.raw[c], study.cooked[c]) for c in _MACROS if study.raw.get(c) and study.cooked.get(c)]
            same, values = _same_values(study.raw, study.cooked)
            unchanged = len(macros) >= 3 and all(math.isclose(a, b, rel_tol=_SAME) for a, b in macros)
            if study.own_raw and (unchanged or _is_copy(same, values)):
                found.append(Copy(pair, study.source, "its raw row", same, values))
            for other in studies[:i]:
                same, values = _same_values(study.cooked, other.cooked)
                if _is_copy(same, values):
                    found.append(Copy(pair, study.source, other.source, same, values))
    return found


def lone_table_cells(data: CookingData) -> dict[tuple[str, str], int]:
    """(food group, method) → studied foods, where every study comes from the computed table."""
    tables: dict[tuple[str, str], set[str]] = {}
    foods: dict[tuple[str, str], int] = {}
    for (ingredient_id, method), studies in data.studies.items():
        cell = (food_group_of(data.ingredients.get(ingredient_id)), method)
        tables.setdefault(cell, set()).update(study.source for study in studies)
        foods[cell] = foods.get(cell, 0) + 1
    # A yield somebody measured is a second opinion too.
    measured = {
        (food_group_of(data.ingredients.get(pair[0])), pair[1])
        for pair in data.studied_yields if _measured(data, pair)
    }
    return {cell: foods[cell] for cell, names in sorted(tables.items()) if names == {_LONE_TABLE} and cell not in measured}


def weight_gains(artifact: dict, data: CookingData) -> list[tuple[Pair, float, str]]:
    """Vegetables and nuts the model makes heavier: each needs a measured yield or a stated reason."""
    found = []
    for ingredient_id, raw in sorted(artifact["raw_index"].items()):
        group = food_group_of(data.ingredients.get(ingredient_id))
        if group not in _WATERY_GROUPS:
            continue
        for method in COOKING_METHODS:
            cooked = cook(artifact, ingredient_id, method, group, raw)
            if cooked.yield_factor > _ROUNDING:
                found.append(((ingredient_id, method), cooked.yield_factor, cooked.yield_basis))
    return found


class Conclusions(NamedTuple):
    """What a person concluded, by the key each list of the audit uses (Knowledge's review/studies.yaml)."""

    cells: dict[tuple[str, str], str]
    borrowed: dict[tuple[str, str, str], str]
    alike: dict[tuple[str, str, str], str]
    gains: dict[tuple[str, str], str]


def read_conclusions(knowledge_dir: Path) -> Conclusions:
    import yaml

    path = knowledge_dir / "review" / "studies.yaml"
    doc = (yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else None) or {}

    def by(section: str, *fields: str) -> dict:
        return {tuple(entry[f] for f in fields): entry["conclusion"] for entry in doc.get(section) or []}

    return Conclusions(
        by("bls_only_cells", "food_group", "method"),
        by("borrowed_raw", "ingredient", "method", "source"),
        by("alike_rows", "ingredient", "method", "source"),
        by("weight_gains", "ingredient", "method"),
    )


def log_audit(artifact: dict, data: CookingData, conclusions: Conclusions) -> None:
    def note(known: dict, key: tuple) -> str:
        return known.get(key, "NO CONCLUSION WRITTEN")

    borrowed, copies = borrowed_raw(data), copied_rows(data)
    log.info("Audit: %d studies compared with the raw row of other tables", len(borrowed))
    for pair, source, yield_factor in borrowed:
        log.info("  %s %s, %s: %.2f. %s", *pair, source, yield_factor, note(conclusions.borrowed, (*pair, source)))
    log.info("Audit: %d cooked rows that share half of their values with another row", len(copies))
    for copy in copies:
        log.info(
            "  %s %s, %s: %d of %d values of %s. %s",
            *copy.pair, copy.source, copy.same, copy.values, copy.of, note(conclusions.alike, (*copy.pair, copy.source)),
        )
    cells = lone_table_cells(data)
    log.info("Audit: %d (food group, method) cells rest on %s alone", len(cells), _LONE_TABLE)
    for cell, foods in cells.items():
        log.info("  %s %s, %d foods: %s", *cell, foods, note(conclusions.cells, cell))
    gains = weight_gains(artifact, data)
    log.info("Audit: %d vegetables and nuts gain weight", len(gains))
    for pair, yield_factor, basis in gains:
        is_known = _measured(data, pair)
        log.info("  %s %s: %.2f, %s", *pair, yield_factor,
                 "measured" if is_known else f"{basis}. {note(conclusions.gains, pair)}")
