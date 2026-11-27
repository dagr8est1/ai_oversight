"""Ground-truth schema and loader for hand-verified extraction fixtures.

The fixture file (`tests/fixtures/ground_truth.json`) holds hand-checked
expected values for a subset of canonical fields on the project's sample
documents, keyed first by `filename` (matching `ParsedDocument.filename` /
`ExtractionResult.source_file`) and then by canonical field name. A document
or field absent from the fixture is simply absent from the returned dict --
callers use `.get()` rather than relying on a `KeyError`.
"""

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel


class GroundTruthField(BaseModel):
    value: Any
    page_or_slide: int
    element_id: str


def load_ground_truth(path: Path) -> dict[str, dict[str, GroundTruthField]]:
    raw = json.loads(Path(path).read_text())
    return {
        filename: {
            field_name: GroundTruthField(**entry)
            for field_name, entry in fields.items()
        }
        for filename, fields in raw.items()
    }
