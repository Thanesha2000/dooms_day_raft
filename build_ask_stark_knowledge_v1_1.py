#!/usr/bin/env python3
"""
ASK STARK: Prepare structured Marvel datasets for retrieval.

Conservative metadata policy:
- Preserve source values; do not invent confidence, verification, or continuity.
- Use explicit status labels when a field is unavailable or not applicable.
- Keep doc_type at the document's top level.
- Keep the persona file out of the factual retrieval corpus.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


DATASET_FILES = {
    "movies": "marvel_movies.json",
    "characters": "marvel_characters.json",
    "events": "marvel_events.json",
    "watch_notes": "doomsday_user_watch_notes.json",
}

COLLECTIONS = {
    "movies": "films",
    "characters": "characters",
    "events": "event_records",
    "watch_notes": "scene_notes",
}

REQUIRED_FIELDS = {
    "movies": ["film_id", "title", "continuity_id"],
    "characters": ["character_id", "canonical_name", "continuity_id"],
    "events": ["event_id", "event_title", "continuity_id"],
    "watch_notes": ["id", "beat", "recollection"],
}

METADATA_SCHEMA_VERSION = "1.1.0"


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing input file: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path.name} must contain a JSON object at the top level.")
    return data


def clean_value(value: Any) -> str:
    """Convert nested JSON values into readable, deterministic text."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (str, int, float)):
        return str(value)
    if isinstance(value, list):
        return "; ".join(
            part for item in value if (part := clean_value(item))
        )
    if isinstance(value, dict):
        parts = []
        for key, item in value.items():
            rendered = clean_value(item)
            if rendered:
                parts.append(f"{key.replace('_', ' ')}: {rendered}")
        return ". ".join(parts)
    return str(value)


def record_to_text(kind: str, record: dict[str, Any]) -> str:
    """Build a compact passage while preserving useful source facts."""
    if kind == "movies":
        fields = [
            ("Film", "title"),
            ("Release year", "release_year"),
            ("Continuity", "continuity_id"),
            ("Category", "category"),
            ("Canon status", "canon_status"),
            ("Release status", "release_status"),
            ("In-universe date", "in_universe_date"),
            ("Main characters", "primary_characters"),
            ("Description", "short_description"),
            ("Spoiler level", "spoiler_level"),
            ("Verification", "verification_status"),
            ("Notes", "notes"),
        ]
    elif kind == "characters":
        fields = [
            ("Character", "canonical_name"),
            ("Aliases", "aliases"),
            ("Continuity", "continuity_id"),
            ("Role", "character_role"),
            ("First film appearance", "first_film_appearance"),
            ("Abilities", "abilities"),
            ("Equipment and technology", "equipment_and_technology"),
            ("Strengths", "strengths"),
            ("Limitations", "known_limitations"),
            ("Affiliations", "affiliations"),
            ("Relationships", "relationships"),
            ("Movie-specific feats", "movie_specific_feats"),
            ("Profile status", "profile_status"),
            ("Notes", "notes"),
        ]
    elif kind == "events":
        fields = [
            ("Event", "event_title"),
            ("Film", "film"),
            ("Release year", "release_year"),
            ("Continuity", "continuity_id"),
            ("Sequence type", "sequence_type"),
            ("Event order", "event_order"),
            ("Characters", "characters"),
            ("What happened", "event_summary"),
            ("Consequence", "consequence"),
            ("Confidence", "confidence"),
            ("Spoiler level", "spoiler_level"),
        ]
    else:
        fields = [
            ("Scene or story beat", "beat"),
            ("Characters", "characters"),
            ("User's recollection", "recollection"),
            ("Consequence", "consequence"),
            ("Confidence", "confidence"),
            ("Needs verification", "verify"),
        ]

    lines = []
    for label, key in fields:
        value = clean_value(record.get(key))
        if value:
            lines.append(f"{label}: {value}")
    return "\n".join(lines)


def first_present(record: dict[str, Any], *keys: str) -> Any:
    """Return the first non-empty source value; do not treat False as missing."""
    for key in keys:
        value = record.get(key)
        if value is not None and value != "":
            return value
    return None


def make_metadata(kind: str, record: dict[str, Any], doc_id: str) -> dict[str, Any]:
    """Normalize metadata without pretending unknown values are verified facts."""
    confidence = record.get("confidence")
    verify = first_present(record, "verify", "verification_status")

    # A character's profile_status describes the profile, not fact verification.
    # It is deliberately not copied into the verify field.
    if verify is None:
        verify_status = "not_assessed"
    else:
        verify_status = clean_value(verify)

    if kind == "watch_notes":
        provenance = "user_recollection_unverified"
    else:
        provenance = "structured_dataset_record"

    # Null continuity is intentional for watch notes until their film/continuity
    # association is explicitly established. Glossary entries are cross-domain.
    continuity_id = record.get("continuity_id")

    spoiler_level = record.get("spoiler_level")
    if spoiler_level is None or spoiler_level == "":
        spoiler_status = "unspecified"
    else:
        spoiler_status = clean_value(spoiler_level)

    if confidence is None or confidence == "":
        confidence_status = "not_assessed"
    else:
        confidence_status = "source_provided"

    return {
        "metadata_schema_version": METADATA_SCHEMA_VERSION,
        "record_id": doc_id,
        "continuity_id": continuity_id,
        "continuity_status": (
            "assigned" if continuity_id not in (None, "") else "unassigned"
        ),
        "film_id": record.get("film_id"),
        "film": record.get("film"),
        "release_year": record.get("release_year"),
        "source_ids": record.get("source_ids", []),
        "confidence": confidence,
        "confidence_status": confidence_status,
        "spoiler_level": spoiler_level,
        "spoiler_status": spoiler_status,
        "provenance": provenance,
        "verify": verify,
        "verification_status": verify_status,
    }


def make_doc(kind: str, record: dict[str, Any], index: int) -> dict[str, Any]:
    id_field = {
        "movies": "film_id",
        "characters": "character_id",
        "events": "event_id",
        "watch_notes": "id",
    }[kind]
    doc_id = str(record.get(id_field) or f"{kind}_{index:04d}")

    title = (
        record.get("title")
        or record.get("canonical_name")
        or record.get("event_title")
        or record.get("beat")
        or doc_id
    )

    return {
        "doc_id": f"{kind}:{doc_id}",
        "doc_type": kind,
        "title": title,
        "text": record_to_text(kind, record),
        "metadata": make_metadata(kind, record, doc_id),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Prepare ASK STARK retrieval documents."
    )
    parser.add_argument(
        "--input-dir", default=".",
        help="Folder containing the source JSON files."
    )
    parser.add_argument(
        "--output-dir", default=".",
        help="Folder for generated output files."
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "project": "ASK STARK",
        "metadata_schema_version": METADATA_SCHEMA_VERSION,
        "status": "passed",
        "inputs": {},
        "document_counts": {},
        "metadata_audit": {},
        "warnings": [],
        "persona_indexed": False,
    }
    documents: list[dict[str, Any]] = []

    for kind, filename in DATASET_FILES.items():
        data = load_json(input_dir / filename)
        collection = COLLECTIONS[kind]
        records = data.get(collection)

        if not isinstance(records, list):
            raise ValueError(f"{filename}: expected '{collection}' to be a list.")

        missing_required = []
        valid_count = 0

        for idx, record in enumerate(records, start=1):
            if not isinstance(record, dict):
                missing_required.append(f"record_{idx}: not an object")
                continue

            missing = [
                field for field in REQUIRED_FIELDS[kind]
                if record.get(field) in (None, "")
            ]
            if missing:
                missing_required.append(
                    f"record_{idx}: missing {', '.join(missing)}"
                )
                continue

            doc = make_doc(kind, record, idx)
            if doc["text"].strip():
                documents.append(doc)
                valid_count += 1

        report["inputs"][filename] = {
            "collection": collection,
            "records_found": len(records),
            "records_indexable": valid_count,
            "records_skipped": len(records) - valid_count,
        }
        report["document_counts"][kind] = valid_count

        if missing_required:
            report["warnings"].extend(
                [f"{filename} — {item}" for item in missing_required]
            )

    # Glossary terms are cross-continuity terminology, not movie plot evidence.
    watch_data = load_json(input_dir / DATASET_FILES["watch_notes"])
    glossary = watch_data.get("glossary", [])
    if not isinstance(glossary, list):
        raise ValueError(
            "doomsday_user_watch_notes.json: expected 'glossary' to be a list."
        )

    glossary_count = 0
    for idx, item in enumerate(glossary, start=1):
        if (
            not isinstance(item, dict)
            or not item.get("term")
            or not item.get("simple_meaning")
        ):
            report["warnings"].append(
                f"doomsday_user_watch_notes.json — invalid glossary item {idx}"
            )
            continue

        term = clean_value(item["term"])
        meaning = clean_value(item["simple_meaning"])

        documents.append({
            "doc_id": f"glossary:{idx:04d}",
            "doc_type": "glossary",
            "title": term,
            "text": f"Term: {term}\nMeaning: {meaning}",
            "metadata": {
                "metadata_schema_version": METADATA_SCHEMA_VERSION,
                "record_id": str(idx),
                "continuity_id": None,
                "continuity_status": "cross_continuity",
                "film_id": None,
                "film": None,
                "release_year": None,
                "source_ids": [],
                "confidence": None,
                "confidence_status": "not_applicable",
                "spoiler_level": "low",
                "spoiler_status": "source_defined",
                "provenance": "plain_language_glossary",
                "verify": None,
                "verification_status": "not_applicable",
            },
        })
        glossary_count += 1

    report["document_counts"]["glossary"] = glossary_count

    # Audit the generated corpus rather than silently filling unknown fields.
    audit_fields = [
        "continuity_id",
        "confidence",
        "confidence_status",
        "spoiler_level",
        "spoiler_status",
        "provenance",
        "verify",
        "verification_status",
    ]
    for field in audit_fields:
        counts = Counter()
        for doc in documents:
            value = doc["metadata"].get(field)
            if value is None or value == "":
                counts["null_or_empty"] += 1
            else:
                counts["populated"] += 1
        report["metadata_audit"][field] = dict(counts)

    report["total_documents"] = len(documents)
    report["persona_rule"] = (
        "stark_persona.json is intentionally excluded from the factual retrieval "
        "index. Load it separately as assistant behaviour configuration."
    )

    output_jsonl = output_dir / "knowledge_documents.jsonl"
    with output_jsonl.open("w", encoding="utf-8") as f:
        for doc in documents:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")

    report["output_file"] = output_jsonl.name
    if report["warnings"]:
        report["status"] = "passed_with_warnings"

    report_path = output_dir / "validation_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"Status: {report['status']}")
    print(f"Documents prepared: {len(documents)}")
    for name, count in report["document_counts"].items():
        print(f"  {name}: {count}")
    print(f"Output: {output_jsonl}")
    print(f"Report: {report_path}")
    print("Metadata audit:")
    for field, counts in report["metadata_audit"].items():
        print(f"  {field}: {counts}")
    if report["warnings"]:
        print(f"Warnings: {len(report['warnings'])}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
