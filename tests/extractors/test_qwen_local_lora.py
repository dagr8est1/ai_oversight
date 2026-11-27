import sys
import types

import pytest

from ai_oversight.config import Settings
from ai_oversight.extractors import qwen_local_lora
from ai_oversight.parsers.document_ir import Element, ParsedDocument


def _doc_with_one_page(text: str, element_id: str = "page1.text0") -> ParsedDocument:
    return ParsedDocument(
        document_id="sha256:x",
        filename="Sample_Internal_AI_Oversight_Report.pdf",
        format="pdf",
        elements=[
            Element(
                element_id=element_id,
                type="text",
                page_or_slide=1,
                method="pymupdf_text_block",
                raw_text=text,
            )
        ],
    )


def test_extract_delegates_to_shared_orchestration_with_injected_generate_fn():
    def fake_generate(prompt: str) -> str:
        return '{"submission_id": {"value": "AI-1", "element_id": "page1.text0"}}'

    doc = _doc_with_one_page("01 / Submission ID\nAI-1")
    result = qwen_local_lora.extract(doc, generate_fn=fake_generate)

    assert result.fields["submission_id"].value == "AI-1"
    assert result.fields["submission_id"].status == "extracted"


def test_default_generate_fn_raises_friendly_error_when_lora_extra_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "mlx_lm", None)

    doc = _doc_with_one_page("some text")

    with pytest.raises(qwen_local_lora.ModelNotAvailableError, match="lora"):
        qwen_local_lora.extract(doc)


def test_default_generate_fn_raises_friendly_error_when_no_adapter_configured(monkeypatch):
    # mlx_lm importable, but Settings.lora_adapter_path is None -- must not
    # reach mlx_lm.load at all with a None/bad path; fail fast instead. The
    # stub module has no `load` attribute at all, so this test would raise
    # AttributeError (not the intended ModelNotAvailableError) if the
    # adapter-path check didn't happen strictly before any attempt to call
    # mlx_lm.load.
    monkeypatch.setitem(sys.modules, "mlx_lm", types.ModuleType("mlx_lm"))

    doc = _doc_with_one_page("some text")
    settings = Settings(lora_adapter_path=None)

    with pytest.raises(qwen_local_lora.ModelNotAvailableError, match="finetune train"):
        qwen_local_lora.extract(doc, settings=settings)
