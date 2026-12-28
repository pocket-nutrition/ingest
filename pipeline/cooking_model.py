"""The estimate for foods nobody studied cooked, and the measure of how right the answers are.

What cooking does to the weight and to the fat of a food is estimated in two layers: the usual
value of the food group for the method (a median), and two small XGBoost regressors that correct
it from the composition of the food. Both are learned from the foods that were studied, and
judged on foods set aside, against the cooked rows of the composition tables.
"""
from __future__ import annotations

import logging
import math
from statistics import mean, median
from typing import NamedTuple

import numpy as np
from sklearn.model_selection import GroupKFold
from xgboost import XGBRegressor

from pipeline.catalogue import food_group_of
from pipeline.cooking import (
    COMPOSITION_COLUMNS, COOKING_METHODS, KCAL_PER_G_FAT, LEACHED_KCAL_PER_G, build_features, estimate, resolve_yield,
)
from pipeline.cooking_studies import STUDY_METHODS, Study, deduced_yield, fat_kept
from pipeline.inheritance import with_inherited_methods
from pipeline.leaching import WATER_METHODS, WEIGHT_NOT_DEDUCED, completed, shares_kept, usual_shares
from pipeline.transform import CookingData
from pipeline.utils import with_usual_method

log = logging.getLogger(__name__)

# Shallow, slow trees: the correction is small next to the food group's usual value, and a
# deeper model did no better on foods set aside.
_MODEL_PARAMS = {
    "n_estimators": 150,
    "max_depth": 3,
    "learning_rate": 0.03,
    "min_child_weight": 5,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "objective": "reg:absoluteerror",
    "random_state": 42,
    "verbosity": 0,
}
_CV_SPLITS = 5
# The usual value of a food group for a method needs a few studied foods behind it. Below, there
# is no estimate: the five "roasted cereals" (gnocchi, pasta bake, maize...) go from 0.7 to 3 and
# say nothing of the next one.
_MIN_FAMILY_FOODS = 8
_UNCHANGED: "Estimate" = (1.0, 1.0)
_WITHIN = 0.15
# Below these amounts per 100 g cooked a relative error says nothing (0.2 g of fat against 0.4 g).
_BENCHMARK_COLUMNS: dict[str, float] = {
    "energy_kcal": 5.0, "protein_g": 2.0, "fat_g": 2.0, "carbohydrates_g": 5.0,
}

Estimate = tuple[float, float]  # (yield, share of its fat the food keeps)


class Example(NamedTuple):
    """One studied food and method: what the estimate is learned from."""

    ingredient_id: str
    method: str
    food_group: str
    raw: dict
    yield_factor: float | None  # yield of a pair studied on the food itself
    fat_kept: float | None      # share of its fat the food keeps, from the studies
    studies: tuple[Study, ...]
    leaches: bool = False       # a fresh vegetable in water: its studies do not say its weight


def examples_of(data: CookingData) -> list[Example]:
    examples: list[Example] = []
    for pair in sorted(set(data.studied_yields) | set(data.studies)):
        ingredient_id, method = pair
        raw = data.profiles.get(ingredient_id)
        if method not in STUDY_METHODS or not raw or raw.get("energy_kcal") is None:
            continue
        studies = tuple(data.studies.get(pair, ()))
        examples.append(Example(
            ingredient_id, method, food_group_of(data.ingredients.get(ingredient_id)), raw,
            data.studied_yields.get(pair),
            fat_kept(list(studies), data.studied_yields[pair]) if studies and pair in data.studied_yields else None,
            studies, ingredient_id in data.fresh_vegetables and method in WEIGHT_NOT_DEDUCED,
        ))
    return examples


def feature_spec_of(examples: list[Example]) -> dict:
    return {
        "methods": list(COOKING_METHODS),
        "composition": list(COMPOSITION_COLUMNS),
        "food_groups": sorted({example.food_group for example in examples}),
    }


# ---------------------------------------------------------------------------
# The estimate: usual value of the food group, corrected from the composition
# ---------------------------------------------------------------------------

def family_estimates(examples: list[Example]) -> dict[str, dict[str, dict]]:
    """food group → method → the usual weight and fat change of the group's studied foods.

    Medians, so that one odd food does not move them; only for the (group, method) pairs with
    enough studied foods.
    """
    cells: dict[tuple[str, str], list[Example]] = {}
    for example in examples:
        if example.yield_factor is not None:
            cells.setdefault((example.food_group, example.method), []).append(example)
    table: dict[str, dict[str, dict]] = {}
    for (group, method), members in cells.items():
        if len(members) < _MIN_FAMILY_FOODS:
            continue
        fat_shares = [member.fat_kept for member in members if member.fat_kept is not None]
        table.setdefault(group, {})[method] = {
            "log_yield": median(math.log(member.yield_factor) for member in members),
            "fat_kept": median(fat_shares) if len(fat_shares) >= _MIN_FAMILY_FOODS else 1.0,
            "foods": len(members),
        }
    return table


def _usual(table: dict, example: Example) -> dict | None:
    return (table.get(example.food_group) or {}).get(example.method)


def _fit_correction(examples: list[Example], spec: dict, table: dict, name: str, value, n_jobs: int) -> XGBRegressor:
    """A model of what is left of a value once the food group's usual one is taken out."""
    known = [e for e in examples if value(e) is not None and _usual(table, e) is not None]
    if not known:
        raise RuntimeError("No studied food to learn from — check the relationships and the cooked mappings")
    X = np.array([build_features(spec, e.raw, e.method, e.food_group) for e in known], dtype=float)
    y = np.array([value(e) - _usual(table, e)[name] for e in known])
    return XGBRegressor(**_MODEL_PARAMS, n_jobs=n_jobs).fit(X, y)


def fit_estimator(examples: list[Example], spec: dict, n_jobs: int = -1) -> dict:
    """The part of the artifact `pipeline.cooking.estimate` reads."""
    usual = family_estimates(examples)
    return {
        "feature_spec": spec,
        "family_estimates": usual,
        "yield_model": _fit_correction(
            examples, spec, usual, "log_yield",
            lambda e: math.log(e.yield_factor) if e.yield_factor else None, n_jobs,
        ),
        "fat_model": _fit_correction(examples, spec, usual, "fat_kept", lambda e: e.fat_kept, n_jobs),
    }


def build_estimator(examples: list[Example], spec: dict) -> tuple[dict, dict]:
    """The estimator with how reliable it is, and the benchmark that says so.

    The reliability (`spread` of each food group and method, `study_noise`) is measured on
    foods set aside, the same run the benchmark reports.
    """
    estimator = fit_estimator(examples, spec)
    held_out = held_out_estimates(examples, spec)
    spreads = estimate_spreads(examples, held_out["estimate"])
    for group, methods in estimator["family_estimates"].items():
        for method, usual in methods.items():
            if (group, method) in spreads:
                usual["spread"] = round(spreads[(group, method)], 4)
    estimator["study_noise"] = round(study_noise(examples), 4)
    return estimator, benchmark(examples, held_out, spreads, estimator["study_noise"])


def _family_only(estimator: dict, example: Example) -> Estimate | None:
    usual = _usual(estimator["family_estimates"], example)
    return (math.exp(usual["log_yield"]), usual["fat_kept"]) if usual else None


# ---------------------------------------------------------------------------
# What the studies of a food say, weighed against the estimate
# ---------------------------------------------------------------------------

def study_noise(examples: list[Example]) -> float:
    """How far one table's weight change is from the other tables of the same food (log scale).

    Standard deviation of a study around the mean of its pair, over the pairs several tables
    studied.
    """
    squares, freedom = 0.0, 0
    for example in examples:
        if len(example.studies) < 2 or example.leaches:
            continue
        logs = [math.log(study.yield_factor) for study in example.studies]
        centre = mean(logs)
        squares += sum((value - centre) ** 2 for value in logs)
        freedom += len(logs) - 1
    return math.sqrt(squares / freedom) if freedom else 0.0


def estimate_spreads(examples: list[Example], held_out: list[Estimate | None]) -> dict[tuple[str, str], float]:
    """(food group, method) → how far the estimate is from the foods it had not seen (log scale).

    Root mean square, on purpose: a group where the estimate is sometimes very wrong (dry
    beans and tofu are both "boiled legumes") must count as unreliable.
    """
    errors: dict[tuple[str, str], list[float]] = {}
    for example, estimated in zip(examples, held_out):
        if estimated is not None and example.yield_factor:
            errors.setdefault((example.food_group, example.method), []).append(
                math.log(example.yield_factor) - math.log(estimated[0])
            )
    return {cell: math.sqrt(mean(error * error for error in values)) for cell, values in errors.items()}


def study_weight(study_count: int, spread: float | None, noise: float) -> float:
    """Share of a food's own studies against the estimate of its food group.

    The usual weighing of two uncertain values: the studies count for more when they are many
    and when the estimate is unreliable for the group (`spread`), for less when tables disagree
    with each other (`noise`). Without a spread there is no estimate to weigh against.
    """
    if not spread:
        return 1.0
    return study_count / (study_count + (noise / spread) ** 2)


def weighed(
    studies: list[Study] | tuple[Study, ...],
    estimated: Estimate | None,
    spread: float | None,
    noise: float,
    known_yield: float | None = None,
    leaches: bool = False,
) -> tuple[float, float | None]:
    """(yield, share of fat kept) of a studied food: its studies weighed against the estimate.

    `known_yield` is a yield Knowledge holds for the pair: it is served as it is, and only the
    fat is weighed. For a food that `leaches`, the studies say nothing of the weight: without a
    known yield it is the estimate's. The fat share is None when no study measured it on a food
    with enough fat.
    """
    studies = list(studies)
    weight = study_weight(len(studies), spread, noise) if estimated is not None else 1.0
    if known_yield:
        yield_factor = known_yield
    elif leaches:
        yield_factor = (estimated or _UNCHANGED)[0]
    elif estimated is None:
        yield_factor = deduced_yield(studies)
    else:
        yield_factor = math.exp(
            weight * math.log(deduced_yield(studies)) + (1.0 - weight) * math.log(estimated[0])
        )
    share = fat_kept(studies, yield_factor)
    if share is not None and estimated is not None:
        share = weight * share + (1.0 - weight) * estimated[1]
    return yield_factor, share


def _leaches(data: CookingData, ingredient_id: str, method: str) -> bool:
    return ingredient_id in data.fresh_vegetables and method in WEIGHT_NOT_DEDUCED


def _weighed_pairs(data: CookingData, estimator: dict) -> dict[tuple[str, str], tuple[float, float | None]]:
    answers = {}
    for (ingredient_id, method), studies in data.studies.items():
        group = food_group_of(data.ingredients.get(ingredient_id))
        usual = (estimator["family_estimates"].get(group) or {}).get(method) or {}
        answers[(ingredient_id, method)] = weighed(
            studies,
            estimate(estimator, data.profiles[ingredient_id], method, group),
            usual.get("spread"),
            estimator["study_noise"],
            data.yields.get(ingredient_id, {}).get(method),
            _leaches(data, ingredient_id, method),
        )
    return answers


def served_yields(data: CookingData, estimator: dict) -> dict[str, dict[str, float]]:
    """ingredient → method → yield: Knowledge's, completed by the ones the table rows give.

    A yield written in Knowledge is served as it is. A pair the tables describe raw and cooked
    without a yield in Knowledge gets the one its studies give, weighed against the estimate.
    A fresh vegetable boiled or steamed is left without one: the estimate answers.
    A variant (`variant_of`) and a shape of a food (`extends`) take the yields they have not from it.
    "Cooked" is the yield of the food's usual method, studies included (see with_usual_method).
    """
    yields = {ingredient_id: dict(methods) for ingredient_id, methods in data.yields.items()}
    for (ingredient_id, method), (yield_factor, _) in _weighed_pairs(data, estimator).items():
        if not _leaches(data, ingredient_id, method):
            yields.setdefault(ingredient_id, {}).setdefault(method, round(yield_factor, 4))
    for link in ("variant_of", "extends"):
        yields = with_inherited_methods(yields, data.ingredients, link)
    return with_usual_method(yields, data.ingredients)


def cooking_vectors(data: CookingData, estimator: dict) -> dict[str, dict[str, dict]]:
    """ingredient → method → what is known of this very food cooked this way.

    - `retention`: Knowledge's nutrient retention for the pair;
    - `fat_kept`: share of its fat the food keeps, from its raw/cooked studies weighed against
      the estimate;
    - `studies`: how many tables studied the pair;
    - `kept`: for a fresh vegetable boiled or steamed, the share of its protein, carbohydrate and
      fibre that stays out of the water (see _kept_in_water).

    A shape of a food (`extends`) is that very food: it carries its parent's.
    """
    vectors: dict[str, dict[str, dict]] = {}
    for (ingredient_id, method), retention in data.retentions.items():
        vectors.setdefault(ingredient_id, {})[method] = {"retention": retention}
    for (ingredient_id, method), (_, share) in _weighed_pairs(data, estimator).items():
        vector = vectors.setdefault(ingredient_id, {}).setdefault(method, {})
        vector["studies"] = len(data.studies[(ingredient_id, method)])
        if share is not None:
            vector["fat_kept"] = round(share, 4)
    vectors = with_inherited_methods(vectors, data.ingredients)
    for (ingredient_id, method), kept in _kept_in_water(data, estimator).items():
        by_method = vectors.get(ingredient_id, {})
        vector = {**by_method.get(method, {}), "kept": {col: round(share, 4) for col, share in kept.items()}}
        vectors[ingredient_id] = {**by_method, method: vector}
    return vectors


def _kept_in_water(data: CookingData, estimator: dict) -> dict[tuple[str, str], dict[str, float]]:
    """(fresh vegetable, method) → the shares its studies give, completed by its food group's usual ones.

    The shares are read at the weight the food is served with, inherited yields included. A shape
    of a food (`extends`) without studies reads its parent's, and is not one more food for the usual.
    """
    yields = served_yields(data, estimator)
    own: dict[tuple[str, str], dict[str, float]] = {}
    for ingredient_id in sorted(data.fresh_vegetables):
        raw = data.profiles[ingredient_id]
        if raw.get("energy_kcal") is None:
            continue
        for method in WATER_METHODS:
            resolved = resolve_yield(yields.get(ingredient_id, {}), method)
            estimated = estimate(estimator, raw, method, food_group_of(data.ingredients.get(ingredient_id)))
            yield_factor = resolved[0] if resolved else (estimated or _UNCHANGED)[0]
            parent = data.ingredients.get(ingredient_id, {}).get("extends")
            studies = data.studies.get((ingredient_id, method)) or data.studies.get((parent, method), [])
            own[(ingredient_id, method)] = shares_kept(studies, yield_factor)
    usual = usual_shares([(pair[1], shares) for pair, shares in own.items() if pair in data.studies], _MIN_FAMILY_FOODS)
    return {pair: kept for pair, shares in own.items() if (kept := completed(shares, usual, pair[1]))}


def family_retention(data: CookingData) -> dict:
    """food group → method → nutrient → the usual retention of the group's studied foods.

    Used for a food Knowledge gives no retention for. Inherited retentions are left out: a
    variant's copy of its parent's values is not one more food.
    """
    values: dict[tuple[str, str, str], list[float]] = {}
    for pair in data.studied_retentions:
        group = food_group_of(data.ingredients.get(pair[0]))
        for col, kept in data.retentions[pair].items():
            values.setdefault((group, pair[1], col), []).append(kept)
    table: dict[str, dict[str, dict[str, float]]] = {}
    for (group, method, col), kept in values.items():
        if len(kept) >= _MIN_FAMILY_FOODS:
            table.setdefault(group, {}).setdefault(method, {})[col] = round(median(kept), 4)
    return table


def example_support(examples: list[Example]) -> dict[str, dict[str, int]]:
    """Studied foods per food group and method: ml lowers its confidence where they are few."""
    support: dict[str, dict[str, int]] = {}
    for example in examples:
        methods = support.setdefault(example.food_group, {})
        methods[example.method] = methods.get(example.method, 0) + 1
    return support


def support_reference(support: dict[str, dict[str, int]]) -> float:
    """The usual number of studied foods of a (group, method): the median over the cells that have any."""
    counts = [count for methods in support.values() for count in methods.values()]
    return float(np.median(counts)) if counts else 0.0


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------

def held_out_estimates(examples: list[Example], spec: dict) -> dict[str, list]:
    """The estimate of every example, made without any study of its own food.

    The foods are split in folds; each fold is estimated from the others, with the full estimate
    and with the food group's usual value alone. Both series are in the order of `examples`;
    None where the other foods of the group are too few to say anything. `kept` is what a fresh
    vegetable keeps in water, as the vegetables of the other folds say.
    """
    groups = np.array([example.ingredient_id for example in examples])
    positions = np.arange(len(examples)).reshape(-1, 1)
    full: list[Estimate | None] = [None] * len(examples)
    family: list[Estimate | None] = [None] * len(examples)
    kept: list[dict[str, float]] = [{} for _ in examples]
    folds = GroupKFold(n_splits=min(_CV_SPLITS, len(set(groups))))
    for train, test in folds.split(positions, groups=groups):
        estimator = fit_estimator([examples[i] for i in train], spec, n_jobs=1)
        usual = _usual_shares([examples[i] for i in train], estimator)
        for i in test:
            example = examples[i]
            if example.leaches:
                example = example._replace(method=_water_method(example))
                kept[i] = completed({}, usual, example.method)
            full[i] = estimate(estimator, example.raw, example.method, example.food_group)
            family[i] = _family_only(estimator, example)
    return {"estimate": full, "family_median": family, "kept": kept}


def _water_method(example: Example) -> str:
    """A vegetable "cooked" without a method is answered as boiled."""
    return example.method if example.method in WATER_METHODS else WATER_METHODS[0]


def _usual_shares(examples: list[Example], estimator: dict) -> dict[str, dict[str, float]]:
    shares = []
    for example in examples:
        if example.leaches and example.method in WATER_METHODS:
            estimated = estimate(estimator, example.raw, example.method, example.food_group) or _UNCHANGED
            shares.append((example.method, shares_kept(example.studies, example.yield_factor or estimated[0])))
    return usual_shares(shares, _MIN_FAMILY_FOODS)


def _cooked_per_100g(raw: dict, estimated: Estimate | None, kept: dict[str, float]) -> dict[str, float]:
    """The four macro values of 100 g of cooked food, from a yield, the share of fat kept and the
    shares of the other macros `kept` out of the water.

    Without an estimate the food is served unchanged, and scored as such.
    """
    yield_factor, share = estimated or _UNCHANGED
    fat_raw = raw.get("fat_g") or 0.0
    fat = fat_raw * share
    lost = {col: (raw.get(col) or 0.0) * (1.0 - kept.get(col, 1.0)) for col in LEACHED_KCAL_PER_G}
    leached_kcal = sum(LEACHED_KCAL_PER_G[col] * grams for col, grams in lost.items())
    return {
        "energy_kcal": max(0.0, raw["energy_kcal"] + KCAL_PER_G_FAT * (fat - fat_raw) - leached_kcal) / yield_factor,
        "protein_g": ((raw.get("protein_g") or 0.0) - lost["protein_g"]) / yield_factor,
        "fat_g": fat / yield_factor,
        "carbohydrates_g": ((raw.get("carbohydrates_g") or 0.0) - lost["carbohydrates_g"]) / yield_factor,
    }


def _mean_cooked(studies: list[Study] | tuple[Study, ...]) -> dict[str, float]:
    result = {}
    for col in _BENCHMARK_COLUMNS:
        values = [study.cooked[col] for study in studies if study.cooked.get(col) is not None]
        if values:
            result[col] = mean(values)
    return result


def _summary(errors: list[float]) -> dict:
    if not errors:
        return {"n": 0}
    return {
        "n": len(errors),
        "median_error": round(float(np.median(errors)), 4),
        "within_15": round(sum(error <= _WITHIN for error in errors) / len(errors), 4),
    }


def _scores(answers: list[tuple[dict[str, float], dict[str, float]]]) -> dict:
    """Relative error of (answer, truth) pairs, per macro nutrient of 100 g of cooked food."""
    errors: dict[str, list[float]] = {col: [] for col in _BENCHMARK_COLUMNS}
    for answer, truth in answers:
        for col, floor in _BENCHMARK_COLUMNS.items():
            if truth.get(col) is not None and truth[col] >= floor and col in answer:
                errors[col].append(abs(answer[col] - truth[col]) / truth[col])
    return {col: _summary(values) for col, values in errors.items()}


def _yield_score(examples: list[Example], estimates: list[Estimate | None]) -> dict:
    return _summary([
        abs((estimated or _UNCHANGED)[0] - example.yield_factor) / example.yield_factor
        for example, estimated in zip(examples, estimates)
        if example.yield_factor is not None
    ])


def benchmark(
    examples: list[Example],
    held_out: dict[str, list],
    spreads: dict[tuple[str, str], float],
    noise: float,
) -> dict:
    """How right the answers are per 100 g of cooked food, against the tables' cooked rows.

    - `unseen_food`: a food estimated as if nobody had studied it, against the mean of its
      tables; with the full estimate, and with the food group's usual value alone.
    - `other_table`: a food several tables studied, each table set aside in turn and answered
      from the others weighed against the estimate (`answer`), and by the other tables' cooked
      rows themselves (`tables_alone`): how far two tables are from each other, which no answer
      can be expected to beat by much. The weight given to the other tables comes from spreads
      and a study noise measured with every table, the one set aside included: `answer` is a
      little flattering. `unseen_food` is not: nothing in it has seen the food it scores.
    """
    studied = [
        (i, example._replace(studies=measured)) for i, example in enumerate(examples)
        if (measured := tuple(study for study in example.studies if study.cooked))
    ]

    unseen = {
        name: {
            "yield": _yield_score(examples, series),
            **_scores([
                (_cooked_per_100g(e.raw, series[i], held_out["kept"][i]), _mean_cooked(e.studies)) for i, e in studied
            ]),
        }
        for name, series in held_out.items() if name != "kept"
    }

    answers, tables_alone = [], []
    for i, example in studied:
        if len(example.studies) < 2:
            continue
        estimated = held_out["estimate"][i]
        for set_aside in example.studies:
            others = [study for study in example.studies if study is not set_aside]
            yield_factor, share = weighed(
                others, estimated, spreads.get((example.food_group, example.method)), noise,
                example.yield_factor if example.leaches else None, example.leaches,
            )
            kept = held_out["kept"][i]
            if example.leaches:
                kept = {**kept, **shares_kept(others, yield_factor)}
            if share is None:
                share = estimated[1] if estimated is not None else 1.0
            answers.append((_cooked_per_100g(example.raw, (yield_factor, share), kept), set_aside.cooked))
            tables_alone.append((_mean_cooked(others), set_aside.cooked))

    return {
        "examples": len(examples),
        "foods": len({example.ingredient_id for example in examples}),
        "without_estimate": sum(estimated is None for estimated in held_out["estimate"]),
        "unseen_food": unseen,
        "other_table": {"answer": _scores(answers), "tables_alone": _scores(tables_alone)},
    }


def log_benchmark(report: dict) -> None:
    def line(label: str, scores: dict) -> str:
        cells = []
        for name in ("yield", *_BENCHMARK_COLUMNS):
            score = scores.get(name) or {}
            if score.get("n"):
                cells.append(
                    f"{name} {score['median_error'] * 100:.1f}% / {score['within_15'] * 100:.0f}% (n={score['n']})"
                )
        return f"  {label:<34s} " + " | ".join(cells)

    log.info(
        "Benchmark on %d studied pairs of %d foods (%d in a food group too little studied to be "
        "estimated, counted as unchanged): median error / share within ±15 %%, per 100 g cooked",
        report["examples"], report["foods"], report["without_estimate"],
    )
    log.info(line("unseen food, estimate", report["unseen_food"]["estimate"]))
    log.info(line("unseen food, group median alone", report["unseen_food"]["family_median"]))
    log.info(line("studied food vs another table", report["other_table"]["answer"]))
    log.info(line("two tables against each other", report["other_table"]["tables_alone"]))
