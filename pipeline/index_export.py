"""Write the search index to files, for a server that installs it instead of training.

Three files, next to the model of the same run:
  product_search.mapping.json  body of the request that creates the index
  product_search.ndjson.gz     ingredients and recipes, in Elasticsearch's bulk format
  SOURCES.md                   the credits of the food tables, which go wherever the values go

No Open Food Facts product goes in. The documents are the ones the pipeline builds, not a copy of
the live index: `_source` leaves `labels.analyzed` out, and a copy could not be searched by name.
"""
from __future__ import annotations

import gzip
import json
import logging
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

MAPPING_FILE = "product_search.mapping.json"
DOCUMENTS_FILE = "product_search.ndjson.gz"
SOURCES_FILE = "SOURCES.md"
EXPORT_FILES = (MAPPING_FILE, DOCUMENTS_FILE, SOURCES_FILE)

_SOURCES_PATH = Path(__file__).with_name(SOURCES_FILE)
_EXPORTED_TYPES = frozenset({"ingredient", "recipe"})


def _json_line(value: dict[str, Any]) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"


def _bulk_lines(document: dict[str, Any]) -> str:
    """The two lines of a document. No `_index`: the reader names the index in the request."""
    doc_id = document["_id"]
    if document["product_type"] not in _EXPORTED_TYPES:
        raise ValueError(f"'{doc_id}' is neither an ingredient nor a recipe: it cannot be published")
    source = {key: value for key, value in document.items() if key != "_id"}
    return _json_line({"index": {"_id": doc_id}}) + _json_line(source)


def clear_export(directory: Path) -> None:
    """Remove the files of the last run, before a new model takes its place next to them."""
    for name in EXPORT_FILES:
        (directory / name).unlink(missing_ok=True)


def write_export(directory: Path, index_body: dict[str, Any], documents: Iterable[dict[str, Any]]) -> None:
    """Write the three files into `directory`, all of them or none."""
    lines = [_bulk_lines(document) for document in documents]
    if not lines:
        raise ValueError("No document to export")
    contents = {
        MAPPING_FILE: (json.dumps(index_body, ensure_ascii=False, indent=2) + "\n").encode(),
        # mtime=0: the same documents give the same file, hence the same checksum.
        DOCUMENTS_FILE: gzip.compress("".join(lines).encode(), mtime=0),
        SOURCES_FILE: _SOURCES_PATH.read_bytes(),
    }
    partial = {name: directory / f"{name}.part" for name in contents}
    try:
        for name, content in contents.items():
            partial[name].write_bytes(content)
        for name, path in partial.items():
            os.replace(path, directory / name)
    finally:
        for path in partial.values():
            path.unlink(missing_ok=True)
    log.info("Exported %d documents to %s, without Open Food Facts", len(lines), directory / DOCUMENTS_FILE)
