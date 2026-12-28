"""A small synthetic catalogue shared by the model tests: meats that lose a quarter of their
weight grilled, grains that triple boiled."""
from __future__ import annotations

from pipeline.cooking_studies import Study
from pipeline.transform import CookingData


def raw_meat(fat: float) -> dict:
    return {"energy_kcal": 100.0 + 9.0 * fat, "water_g": 78.0 - fat, "protein_g": 21.0, "fat_g": fat,
            "carbohydrates_g": 0.0}


def raw_grain(i: int) -> dict:
    return {"energy_kcal": 350.0, "water_g": 11.0 + i * 0.1, "protein_g": 10.0, "fat_g": 1.5,
            "carbohydrates_g": 72.0}


def study(source: str, raw: dict, yield_factor: float, fat_share: float = 0.85) -> Study:
    cooked = {
        "energy_kcal": raw["energy_kcal"] / yield_factor,
        "protein_g": raw["protein_g"] / yield_factor,
        "fat_g": raw["fat_g"] * fat_share / yield_factor,
        "carbohydrates_g": raw["carbohydrates_g"] / yield_factor,
    }
    return Study(source, yield_factor, raw["fat_g"], cooked["fat_g"], cooked)


def catalogue(meats: int = 12, grains: int = 10) -> CookingData:
    ingredients, profiles, studies, yields, studied_yields = {}, {}, {}, {}, {}
    for i in range(meats):
        slug = f"meat_{i}"
        ingredients[slug] = {"food_group": "meat"}
        profiles[slug] = raw_meat(4.0 + i)
        yield_factor = 0.72 + 0.005 * i
        studies[(slug, "grilled")] = [study("ciqual", profiles[slug], yield_factor),
                                      study("bls", profiles[slug], yield_factor + 0.04)]
        studied_yields[(slug, "grilled")] = yield_factor + 0.02
    for i in range(grains):
        slug = f"grain_{i}"
        ingredients[slug] = {"food_group": "cereal"}
        profiles[slug] = raw_grain(i)
        yields[slug] = {"boiled": 2.8 + 0.02 * i}
        studied_yields[(slug, "boiled")] = 2.8 + 0.02 * i
    ingredients["sugar"] = {"food_group": "sweetener"}
    profiles["sugar"] = {"energy_kcal": 400.0, "water_g": 0.0, "protein_g": 0.0, "fat_g": 0.0, "carbohydrates_g": 100.0}
    ingredients["ostrich"] = {"food_group": "meat"}
    profiles["ostrich"] = raw_meat(3.0)
    retentions = {("meat_0", "grilled"): {"vitamin_c_mg": 0.6}}
    return CookingData(ingredients, profiles, studies, yields, studied_yields, retentions, frozenset(retentions))
