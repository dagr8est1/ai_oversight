from datetime import UTC, datetime

from ai_oversight.evaluation import compare_to_ground_truth
from ai_oversight.ground_truth import GroundTruthField
from ai_oversight.schemas import ExtractionResult, FieldValue


def test_compare_to_ground_truth_matches_equal_values():
    result = ExtractionResult(
        document_id="x", source_file="x.pdf", extracted_at=datetime.now(UTC),
        fields={"submission_id": FieldValue(value="AI-1", status="extracted")},
    )
    gt = {"submission_id": GroundTruthField(value="AI-1", page_or_slide=1, element_id="e0")}

    comparisons = compare_to_ground_truth(result, gt)

    assert comparisons[0].match is True


def test_compare_to_ground_truth_reports_no_ground_truth_as_none_not_false():
    result = ExtractionResult(
        document_id="x", source_file="x.pdf", extracted_at=datetime.now(UTC),
        fields={"submission_id": FieldValue(value="AI-1", status="extracted")},
    )

    comparisons = compare_to_ground_truth(result, {})

    assert comparisons[0].match is None


def test_compare_to_ground_truth_compares_the_value_of_a_non_extracted_field_too():
    # a conflicting/ambiguous/needs_review field still carries a real value
    # worth comparing -- see FieldValue.confidence's own docstring on why
    # these statuses aren't treated as empty elsewhere in the codebase
    result = ExtractionResult(
        document_id="x", source_file="x.pdf", extracted_at=datetime.now(UTC),
        fields={"submission_id": FieldValue(value="AI-1", status="needs_review")},
    )
    gt = {"submission_id": GroundTruthField(value="AI-1", page_or_slide=1, element_id="e0")}

    comparisons = compare_to_ground_truth(result, gt)

    assert comparisons[0].match is True
