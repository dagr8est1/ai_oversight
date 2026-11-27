from datetime import UTC, datetime

from ai_oversight.evaluation import FieldComparison, compare_to_ground_truth, format_report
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


def test_compare_to_ground_truth_records_the_result_source_file_as_document():
    result = ExtractionResult(
        document_id="x", source_file="internal.pdf", extracted_at=datetime.now(UTC),
        fields={"submission_id": FieldValue(value="AI-1", status="extracted")},
    )
    gt = {"submission_id": GroundTruthField(value="AI-1", page_or_slide=1, element_id="e0")}

    comparisons = compare_to_ground_truth(result, gt)

    assert comparisons[0].document == "internal.pdf"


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


def test_format_report_groups_comparisons_by_document_and_shows_both_files():
    results_by_backend = {
        "rules": [
            FieldComparison(
                field="submission_id", extracted_value="AI-1", ground_truth_value="AI-1",
                match=True, document="internal.pdf",
            ),
            FieldComparison(
                field="submission_id", extracted_value="EXT-1", ground_truth_value="EXT-1",
                match=True, document="external.pptx",
            ),
        ],
    }

    report = format_report(results_by_backend, total_documents=2)

    assert "internal.pdf" in report
    assert "external.pptx" in report
    assert "rules: 2/2 documents evaluated" in report


def test_format_report_coverage_line_shows_a_backend_that_failed_on_one_document():
    # rules succeeded on both documents, lora only produced comparisons for
    # one -- the coverage line must make that visible rather than letting
    # lora's matched/total summary silently shrink with no indication why.
    results_by_backend = {
        "rules": [
            FieldComparison(
                field="submission_id", extracted_value="AI-1", ground_truth_value="AI-1",
                match=True, document="internal.pdf",
            ),
            FieldComparison(
                field="submission_id", extracted_value="EXT-1", ground_truth_value="EXT-1",
                match=True, document="external.pptx",
            ),
        ],
        "qwen_local_lora": [
            FieldComparison(
                field="submission_id", extracted_value="AI-1", ground_truth_value="AI-1",
                match=True, document="internal.pdf",
            ),
        ],
    }

    report = format_report(results_by_backend, total_documents=2)

    assert "rules: 2/2 documents evaluated" in report
    assert "qwen_local_lora: 1/2 documents evaluated" in report
