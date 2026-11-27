"""Diff a backend's extraction result against a hand-verified ground-truth
fixture (see `ai_oversight.ground_truth`), for the `evaluate` CLI command.

This module is read-only analysis: it never writes a report file and never
touches `batch`, `csv_writer`, or `html_report_writer`, which stay built
around one `ExtractionResult` per file for a single backend.
"""

from dataclasses import dataclass
from typing import Any

from ai_oversight.ground_truth import GroundTruthField
from ai_oversight.schemas import ExtractionResult


@dataclass
class FieldComparison:
    field: str
    extracted_value: Any
    ground_truth_value: Any | None
    # None means there's no ground-truth entry for this field at all --
    # distinct from False, which means a ground-truth entry exists and the
    # extracted value disagrees with it.
    match: bool | None
    # Which document this comparison came from (ExtractionResult.source_file)
    # -- without this, comparisons from several documents flattened into one
    # backend's list couldn't be told apart, and a backend's silently
    # shrunk denominator (one document it failed on) was invisible.
    document: str


def compare_to_ground_truth(
    result: ExtractionResult, document_ground_truth: dict[str, GroundTruthField]
) -> list[FieldComparison]:
    """Compare every field in `result` against `document_ground_truth`.

    A field's value is compared regardless of its status -- a
    `needs_review`/`conflicting`/`ambiguous` field still carries a real
    value worth checking, not just an `extracted` one.
    """
    comparisons = []
    for field_name, field_value in result.fields.items():
        ground_truth_field = document_ground_truth.get(field_name)
        if ground_truth_field is None:
            comparisons.append(
                FieldComparison(
                    field=field_name,
                    extracted_value=field_value.value,
                    ground_truth_value=None,
                    match=None,
                    document=result.source_file,
                )
            )
        else:
            comparisons.append(
                FieldComparison(
                    field=field_name,
                    extracted_value=field_value.value,
                    ground_truth_value=ground_truth_field.value,
                    match=field_value.value == ground_truth_field.value,
                    document=result.source_file,
                )
            )
    return comparisons


def format_report(results_by_backend: dict[str, list[FieldComparison]], total_documents: int = 0) -> str:
    """Render a plain-text report, one section per backend: comparisons are
    grouped under a heading per document (so a line can always be traced
    back to which document it came from), followed by a document-coverage
    line (how many of `total_documents` this backend actually produced any
    comparisons for -- a backend that failed on one document still shows up
    with a visibly smaller numerator here, rather than silently shrinking
    the matched/total summary's denominator with no indication why) and a
    summary line of matched/total among fields that *have* ground truth.
    Fields with no ground truth (`match is None`) are listed separately and
    never counted toward either the matched or the total count.
    """
    sections = []
    for backend, comparisons in results_by_backend.items():
        lines = [f"== {backend} =="]
        by_document: dict[str, list[FieldComparison]] = {}
        for comparison in comparisons:
            by_document.setdefault(comparison.document, []).append(comparison)

        matched = 0
        total_with_ground_truth = 0
        for document, doc_comparisons in by_document.items():
            lines.append(f"  -- {document} --")
            no_ground_truth = []
            for comparison in doc_comparisons:
                if comparison.match is None:
                    no_ground_truth.append(comparison.field)
                    continue
                total_with_ground_truth += 1
                if comparison.match:
                    matched += 1
                    lines.append(f"    MATCH    {comparison.field}: {comparison.extracted_value!r}")
                else:
                    lines.append(
                        f"    MISMATCH {comparison.field}: extracted={comparison.extracted_value!r} "
                        f"ground_truth={comparison.ground_truth_value!r}"
                    )
            for field in no_ground_truth:
                lines.append(f"    NO GROUND TRUTH {field}")
        lines.append(f"  {backend}: {len(by_document)}/{total_documents} documents evaluated")
        lines.append(f"  summary: {matched}/{total_with_ground_truth} matched (ground truth available)")
        sections.append("\n".join(lines))
    return "\n\n".join(sections)
