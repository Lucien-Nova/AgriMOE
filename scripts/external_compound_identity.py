"""Create compound scoring identities without changing source prediction rows."""

from __future__ import annotations

import json


def for_scoring_rows(rows: list[dict]) -> list[dict]:
    """Return ordered copies with unique dataset/split/question scoring IDs."""
    converted: list[dict] = []
    seen: set[str] = set()
    for position, row in enumerate(rows):
        identity = []
        for field in ("dataset", "split", "question_id"):
            value = row.get(field)
            if not isinstance(value, str) or not value:
                raise ValueError(f"Row {position}: {field} must be a nonempty string")
            identity.append(value)
        sample_id = json.dumps(identity, ensure_ascii=False, separators=(",", ":"))
        if sample_id in seen:
            raise ValueError(f"Row {position}: duplicate compound identity")
        seen.add(sample_id)
        converted.append({**row, "sample_id": sample_id})
    return converted
