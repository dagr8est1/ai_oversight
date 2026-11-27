import json

from ai_oversight.finetune.dataset import build_examples
from ai_oversight.ground_truth import GroundTruthField
from ai_oversight.parsers.document_ir import Element, ParsedDocument


def test_build_examples_includes_only_fields_whose_citation_is_in_that_chunk():
    doc = ParsedDocument(
        document_id="sha256:x", filename="x.pdf", format="pdf",
        elements=[
            Element(element_id="page1.kv0", type="key_value", page_or_slide=1, method="m",
                    content={"label": "Submission ID", "value": "AI-1"}),
        ],
    )
    gt = {"submission_id": GroundTruthField(value="AI-1", page_or_slide=1, element_id="page1.kv0")}

    examples = build_examples(doc, gt)

    assert len(examples) == 1
    completion = json.loads(examples[0]["completion"])
    assert completion == {"submission_id": {"value": "AI-1", "element_id": "page1.kv0"}}
    assert "page1.kv0" in examples[0]["prompt"]


def test_build_examples_emits_empty_object_completion_for_a_chunk_with_no_matching_ground_truth():
    doc = ParsedDocument(
        document_id="sha256:x", filename="x.pdf", format="pdf",
        elements=[Element(element_id="page1.text0", type="text", page_or_slide=1, method="m", raw_text="irrelevant")],
    )

    examples = build_examples(doc, {})

    assert len(examples) == 1
    assert examples[0]["completion"] == "{}"
