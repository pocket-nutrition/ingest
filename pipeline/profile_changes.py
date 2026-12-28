"""Which raw profiles change between two versions of the Knowledge repository.

    git -C ../knowledge worktree add /tmp/before <commit>
    python -m pipeline.profile_changes --before /tmp/before --after ../knowledge --tables <tables>
"""
from __future__ import annotations

import argparse
from pathlib import Path

from pipeline.offline import load_cooking_data

SHOWN = ("energy_kcal", "protein_g", "fat_g", "carbohydrates_g")


def profile_changes(before: dict[str, dict], after: dict[str, dict]) -> dict[str, tuple[dict | None, dict | None]]:
    """Ingredient → (old profile, new profile), for the ones that differ."""
    return {
        ingredient_id: (before.get(ingredient_id), after.get(ingredient_id))
        for ingredient_id in sorted(before.keys() | after.keys())
        if before.get(ingredient_id) != after.get(ingredient_id)
    }


def _text(profile: dict | None) -> str:
    if profile is None:
        return "none"
    return "/".join("-" if profile.get(key) is None else f"{profile[key]:.1f}" for key in SHOWN)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--tables", type=Path, required=True)
    args = parser.parse_args()
    before, after = (load_cooking_data(path, args.tables).profiles for path in (args.before, args.after))
    changes = profile_changes(before, after)
    print(f"{len(changes)} raw profiles change ({', '.join(SHOWN)} per 100 g):")
    for ingredient_id, (old, new) in changes.items():
        print(f"  {ingredient_id}: {_text(old)} -> {_text(new)}")


if __name__ == "__main__":
    main()
