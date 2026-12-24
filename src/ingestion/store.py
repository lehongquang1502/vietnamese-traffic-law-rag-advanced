"""Persist one document per file and build a shared parent lookup."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from src.config import DOCUMENTS
from src.ingestion.legal_parser import parse_file
from src.ingestion.text_splitter import build_chunks


def ingest(source: Path, document_id: str, directory: Path = DOCUMENTS) -> Path:
    if not document_id or not all(c.isalnum() or c in "-_" for c in document_id):
        raise ValueError("Use letters, numbers, hyphens or underscores for document_id")
    if source.suffix.lower() == ".json":
        document = json.loads(source.read_text(encoding="utf-8"))
        if document["document_id"] != document_id:
            raise ValueError("The JSON document_id must match the requested ID")
    elif source.suffix.lower() == ".pdf":
        document = {
            "document_id": document_id,
            "source_file": source.name,
            "chapters": parse_file(source),
        }
    else:
        raise ValueError("Expected a text PDF or exported legal JSON")
    parents, children = build_chunks(document)
    if not children:
        raise ValueError(f"No legal passages found in {source}")
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / f"{document_id}.json"
    with NamedTemporaryFile(
        "w", encoding="utf-8", dir=directory, delete=False
    ) as stream:
        temp = Path(stream.name)
    try:
        payload = {**document, "parents": parents, "children": children}
        temp.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        temp.replace(destination)
    finally:
        temp.unlink(missing_ok=True)
    return destination


def load_corpus(directory: Path = DOCUMENTS) -> tuple[dict, list]:
    parents, children = {}, []
    seen = set()
    for path in sorted(directory.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        for parent in data["parents"]:
            if parent["id"] in parents:
                raise ValueError(f"Duplicate parent {parent['id']}")
            parents[parent["id"]] = parent
        for child in data["children"]:
            if child["id"] in seen or child["parent_id"] not in parents:
                raise ValueError(f"Invalid child {child['id']}")
            children.append(child)
            seen.add(child["id"])
    if not children:
        raise ValueError("Run the ingest command first")
    return parents, children
