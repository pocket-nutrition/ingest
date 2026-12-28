"""Raw/cooked studies: what the composition tables measured on a food before and after cooking.

A study is one table that describes the same food raw and cooked by one method. From the dry
matter that cooking cannot create it gives how much the weight changed, and from there how much
of its fat the food kept. A fresh vegetable cooked in water is the exception: it loses dry matter,
see pipeline.leaching. No table is the reference: the studies of a food are averaged.
"""
from __future__ import annotations

from statistics import mean
from typing import NamedTuple

from pipeline.cooking import COOKING_METHODS, GENERIC_METHOD
from pipeline.sync_variants import StateRow, base_profile, state_profile, weight_only_profile

STUDY_METHODS = (*COOKING_METHODS, GENERIC_METHOD)

# A cooked weight below a quarter of the raw one, or above six times, is not a cooking yield:
# the two rows do not describe the same food.
_MIN_YIELD = 0.25
_MAX_YIELD = 6.0
# Protein is not created or destroyed by cooking: when the cooked row, brought back to the raw
# weight, holds a quarter more or less protein than the raw row, the rows are not the same food
# (a lean cooked cut against a raw row that mixes fatty ones).
_PROTEIN_CHECK_MIN_G = 5.0
_PROTEIN_CHECK_RANGE = (0.75, 1.25)
_MIN_PROTEIN_FOR_YIELD_G = 10.0
# Nor is fat created: a cooked row that, brought back to the raw weight, holds a quarter more fat
# than the raw row (and at least a gram more) was cooked with added fat, breaded, or is another
# product (a lean raw bacon against a streaky fried one). A study with an added ingredient is
# left out, as in Knowledge's yield studies.
_MAX_FAT_KEPT = 1.25
_FAT_GAIN_TOLERANCE_G = 1.0
# Under two grams of fat in the raw food, the share of it that cooking leaves is noise
# (0.3 g against 0.5 g).
_MIN_FAT_FOR_SHARE_G = 2.0


class Study(NamedTuple):
    """One table's raw and cooked rows of a food, compared."""

    source: str
    yield_factor: float       # cooked weight / raw weight, deduced from the dry matter
    fat_raw: float | None     # per 100 g raw
    fat_cooked: float | None  # per 100 g cooked
    cooked: dict              # the cooked row, per 100 g cooked; empty when only the weight counts
    raw: dict = {}            # the raw row it is compared with, per 100 g raw
    own_raw: bool = False     # the raw row is of the same table


def deduce_yield(raw: dict, cooked: dict) -> float | None:
    """Cooked/raw weight ratio from what cooking cannot create.

    The dry matter without its fat is conserved: water leaves or enters, fat melts out or is
    absorbed, the rest stays. So its concentration tells the weight change. Without water values
    (USDA rows), protein plays the same part for foods that have enough of it.
    """
    water_raw, water_cooked = raw.get("water_g"), cooked.get("water_g")
    fat_raw, fat_cooked = raw.get("fat_g"), cooked.get("fat_g")
    if None not in (water_raw, water_cooked, fat_raw, fat_cooked):
        dry_raw = 100.0 - water_raw - fat_raw
        dry_cooked = 100.0 - water_cooked - fat_cooked
        if dry_raw > 1.0 and dry_cooked > 1.0:
            return dry_raw / dry_cooked
    protein_raw, protein_cooked = raw.get("protein_g"), cooked.get("protein_g")
    if protein_raw and protein_cooked and protein_raw >= _MIN_PROTEIN_FOR_YIELD_G:
        return protein_raw / protein_cooked
    return None


def _same_protein(raw: dict, cooked: dict, yield_factor: float) -> bool:
    """False when the cooked row holds far more or far less protein than the raw food had."""
    protein_raw, protein_cooked = raw.get("protein_g"), cooked.get("protein_g")
    if not protein_raw or protein_cooked is None or protein_raw < _PROTEIN_CHECK_MIN_G:
        return True
    return _PROTEIN_CHECK_RANGE[0] <= protein_cooked * yield_factor / protein_raw <= _PROTEIN_CHECK_RANGE[1]


def weight_only_study(source: str, raw: dict, fried: dict, own_raw: bool) -> Study | None:
    """The weight of a vegetable fried in oil, without the oil: nothing else of the row is used.

    The oil is an ingredient of its own, with its own weight, so the fat the row gained is taken
    out of the cooked weight.
    """
    with_oil = deduce_yield(raw, fried)
    fat_raw, fat_fried = raw.get("fat_g"), fried.get("fat_g")
    if with_oil is None or fat_raw is None or fat_fried is None or not _same_protein(raw, fried, with_oil):
        return None
    yield_factor = with_oil - max(0.0, fat_fried * with_oil - fat_raw) / 100.0
    if not _MIN_YIELD <= yield_factor <= _MAX_YIELD:
        return None
    return Study(source, yield_factor, None, None, {}, raw, own_raw)


def study_of(source: str, raw: dict, cooked: dict, own_raw: bool = False) -> Study | None:
    """The study a table's raw and cooked profiles make, or None when they are not one food."""
    yield_factor = deduce_yield(raw, cooked)
    if yield_factor is None or not _MIN_YIELD <= yield_factor <= _MAX_YIELD:
        return None
    if not _same_protein(raw, cooked, yield_factor):
        return None
    fat_raw, fat_cooked = raw.get("fat_g"), cooked.get("fat_g")
    if fat_raw is not None and fat_cooked is not None:
        fat_left = fat_cooked * yield_factor
        if fat_left > _MAX_FAT_KEPT * fat_raw and fat_left - fat_raw > _FAT_GAIN_TOLERANCE_G:
            return None
    return Study(source, yield_factor, fat_raw, fat_cooked, cooked, raw, own_raw)


def studies_of(rows: list[StateRow], method: str) -> list[Study]:
    """One study per table that has cooked rows of the food for this method.

    The raw side is the same table's raw rows, so that a table's own habits (its samples, its
    methods of analysis) cancel out; the food's overall raw profile when the table has none.
    """
    overall_raw = base_profile(rows)
    if overall_raw is None:
        return []
    studies: list[Study] = []
    for source in sorted({row.source for row in rows if row.state == method}):
        cooked = state_profile(rows, method, source)
        own_raw = base_profile(rows, source)
        raw = own_raw or overall_raw
        if cooked:
            study = study_of(source, raw, cooked, own_raw is not None)
        else:
            study = weight_only_study(source, raw, weight_only_profile(rows, method, source), own_raw is not None)
        if study is not None:
            studies.append(study)
    return studies


def deduced_yield(studies: list[Study]) -> float:
    """The weight change the studies agree on: their mean."""
    return mean(study.yield_factor for study in studies)


def fat_kept(studies: list[Study], yield_factor: float) -> float | None:
    """Share of its fat the food keeps once cooked, mean of the studies that measured fat.

    `yield_factor` is the weight change the food is served with: the fat left is what the
    cooked rows hold per 100 g, times that weight, so that the cooked food comes out with the
    fat the tables found in it.
    """
    shares = [
        study.fat_cooked * yield_factor / study.fat_raw
        for study in studies
        if study.fat_raw is not None and study.fat_cooked is not None and study.fat_raw >= _MIN_FAT_FOR_SHARE_G
    ]
    return mean(shares) if shares else None
