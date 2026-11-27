import json

from ai_oversight.ground_truth import load_ground_truth


def test_load_ground_truth_returns_nested_dict_keyed_by_filename_and_field(tmp_path):
    fixture = tmp_path / "gt.json"
    fixture.write_text(json.dumps({
        "Sample_Internal_AI_Oversight_Report.pdf": {
            "submission_id": {"value": "AI-INT-2026-041", "page_or_slide": 2, "element_id": "page2.kv0"}
        }
    }))

    gt = load_ground_truth(fixture)

    field = gt["Sample_Internal_AI_Oversight_Report.pdf"]["submission_id"]
    assert field.value == "AI-INT-2026-041"
    assert field.page_or_slide == 2
    assert field.element_id == "page2.kv0"


def test_load_ground_truth_omits_undocumented_documents_and_fields(tmp_path):
    fixture = tmp_path / "gt.json"
    fixture.write_text(json.dumps({"some_other_file.pdf": {}}))

    gt = load_ground_truth(fixture)

    assert gt.get("Sample_Internal_AI_Oversight_Report.pdf") is None
    assert gt["some_other_file.pdf"] == {}
