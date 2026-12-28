"""Build the cooking model from local files and print its benchmark, without the cluster.

    python -m pipeline.offline --knowledge ../pocket-nutrition-knowledge --tables <dir>

`--knowledge` is a clone of the Knowledge repository. `--tables` is a directory holding one CSV
export, with header, of each source table: ciqual_foods.csv, mccance_foods.csv,
usda_foundation_foods.csv, usda_sr_foods.csv, bls_foods.csv, efsa_fcdb_foods.csv
(`COPY (SELECT * FROM <table>) TO STDOUT WITH CSV HEADER`).

It runs the very code of the ingest run (pipeline.transform.assemble, pipeline.train.build_artifact),
so a change of mappings, relationships or ingredients can be judged in a minute before it is
pushed, and ends with what the studies rest on (pipeline.audit). Needs PyYAML, which the ingest image does not ship.
"""
from __future__ import annotations

import argparse
import csv
import logging
import re
from pathlib import Path

from pipeline.audit import log_audit, read_conclusions
from pipeline.inheritance import with_inherited_fields
from pipeline.sync_variants import load_rows_by_ingredient
from pipeline.train import build_artifact
from pipeline.transform import CookingData, assemble
from pipeline.utils import is_used

log = logging.getLogger(__name__)

# The key column of each source table, as the fetchers of pipeline.sync_variants query it.
_TABLE_KEYS: dict[str, tuple[str, ...]] = {
    "ciqual_foods": ("alim_code",),
    "mccance_foods": ("food_code",),
    "usda_foundation_foods": ("fdc_id",),
    "usda_sr_foods": ("fdc_id",),
    "bls_foods": ("bls_code",),
    "efsa_fcdb_foods": ("dataset", "food_code"),
}
_TABLE_IN_QUERY = re.compile(r"FROM\s+(\w+)", re.IGNORECASE)

# Same list as `_MEASURED_YIELD_SOURCES` in pocket-nutrition-community/app/loader.py.
_MEASURED_YIELD_SOURCES = frozenset({
    "fsanz_npc", "usda_ah102", "usda_yield", "usda_yield_mp_r2", "livsmedelsverket_yield",
})


def _cell(value: str) -> float | str | None:
    if value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return value


class _Result:
    def __init__(self, row: dict | None) -> None:
        self._row = row

    def mappings(self) -> "_Result":
        return self

    def first(self) -> dict | None:
        return self._row


class CsvSession:
    """Answers the single-row queries of pipeline.sync_variants from CSV exports of the tables."""

    def __init__(self, tables_dir: Path) -> None:
        self._tables: dict[str, dict[tuple[str, ...], dict]] = {}
        for table, keys in _TABLE_KEYS.items():
            with open(tables_dir / f"{table}.csv", newline="", encoding="utf-8") as handle:
                self._tables[table] = {
                    tuple(row[key] for key in keys): row for row in csv.DictReader(handle)
                }

    def execute(self, statement, params: dict) -> _Result:
        table = _TABLE_IN_QUERY.search(str(statement)).group(1)
        # Parameters come in the order of the key columns: (dataset, code) or a single id.
        key = tuple(str(value) for value in params.values())
        row = self._tables[table].get(key)
        return _Result(None if row is None else {col: _cell(value) for col, value in row.items()})

    def close(self) -> None:
        pass


def _yaml_documents(directory: Path) -> list[dict]:
    import yaml

    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    documents = []
    for path in sorted(directory.rglob("*.yaml")):
        with open(path, encoding="utf-8") as handle:
            document = yaml.load(handle, Loader=loader)
        if isinstance(document, dict):
            documents.append(document)
    return documents


def _aggregate_relationships(entries: list[dict]) -> dict | None:
    """The studies of one pair merged as pocket-nutrition-community does when it loads them.

    Copy of `_aggregate_relationships` in pocket-nutrition-community/app/loader.py: keep both alike.
    """
    kept = [entry for entry in entries if not entry.get("ignored")]
    if not kept:
        return None
    if len(kept) == 1:
        return kept[0]
    by_source: dict[str, list[dict]] = {}
    for entry in kept:
        if entry.get("yield_factor") is not None:
            by_source.setdefault(entry.get("source") or "", []).append(entry)
    measured = {source: es for source, es in by_source.items() if source in _MEASURED_YIELD_SOURCES}
    used = measured or by_source
    study_yields = [sum(e["yield_factor"] for e in es) / len(es) for es in used.values()]
    used_entries = [entry for es in used.values() for entry in es] or kept

    def confidence(entry: dict) -> float:
        return entry.get("confidence") or 0.0

    base = max(used_entries, key=confidence)
    with_retention = [e for e in sorted(kept, key=confidence, reverse=True) if e.get("nutrient_retention")]
    return {
        **base,
        **({"nutrient_retention": with_retention[0]["nutrient_retention"]} if with_retention else {}),
        **({"yield_factor": round(sum(study_yields) / len(study_yields), 4)} if study_yields else {}),
    }


def load_knowledge(knowledge_dir: Path) -> tuple[dict[str, dict], list[dict], list[dict]]:
    """(ingredients, relationships, mappings) as ingest reads them from Redis."""
    ingredients = {doc["id"]: doc for doc in _yaml_documents(knowledge_dir / "ingredients") if doc.get("id")}
    staged: dict[tuple[str, str], list[dict]] = {}
    for doc in _yaml_documents(knowledge_dir / "cooking_relationships"):
        if doc.get("raw_id") and doc.get("cooking_method"):
            staged.setdefault((doc["raw_id"], doc["cooking_method"]), []).append(doc)
    relationships = [
        merged for entries in staged.values() if (merged := _aggregate_relationships(entries)) is not None
    ]
    mappings = [
        {**doc, "source_id": str(doc["source_id"])}
        for doc in _yaml_documents(knowledge_dir / "source_mappings")
        if doc.get("canonical_ingredient_id") and is_used(doc)
        and doc.get("source") and doc.get("source_id") is not None
    ]
    return with_inherited_fields(ingredients), relationships, mappings


def load_cooking_data(knowledge_dir: Path, tables_dir: Path) -> CookingData:
    ingredients, relationships, mappings = load_knowledge(knowledge_dir)
    log.info(
        "Knowledge: %d ingredients, %d relationships, %d linked mappings",
        len(ingredients), len(relationships), len(mappings),
    )
    rows = load_rows_by_ingredient(mappings=mappings, ingredients=ingredients, session=CsvSession(tables_dir))
    return assemble(ingredients, relationships, rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--knowledge", type=Path, required=True, help="clone of the Knowledge repository")
    parser.add_argument("--tables", type=Path, required=True, help="directory of the source tables' CSV exports")
    parser.add_argument("--artifact", type=Path, help="also write the model artifact to this file")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    data = load_cooking_data(args.knowledge, args.tables)
    artifact = build_artifact(data)
    log_audit(artifact, data, read_conclusions(args.knowledge))
    if args.artifact:
        import joblib

        joblib.dump(artifact, args.artifact)
        log.info("Artifact written to %s", args.artifact)


if __name__ == "__main__":
    main()
