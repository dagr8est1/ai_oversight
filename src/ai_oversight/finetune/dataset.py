"""Builds LoRA fine-tuning examples (prompt/completion pairs) from a parsed
document and its hand-verified ground-truth fields.

Each example's prompt is exactly the prompt `qwen_local` would send at
inference time for one chunk (`_build_prompt`); its completion is the JSON
object a correct model response for that chunk would contain -- only the
ground-truth fields whose citation (`element_id`) actually falls inside that
chunk, so a chunk with no matching ground truth gets completion `"{}"`
instead of being skipped (teaching the model what a non-match looks like
matters just as much as what a match looks like).
"""

import json

from ai_oversight.extractors._local_llm_shared import _build_prompt, _chunk_by_page
from ai_oversight.ground_truth import GroundTruthField
from ai_oversight.parsers.document_ir import ParsedDocument


def build_examples(
    doc: ParsedDocument, document_ground_truth: dict[str, GroundTruthField]
) -> list[dict]:
    examples = []
    for chunk in _chunk_by_page(doc):
        completion = {
            field_name: {"value": gt.value, "element_id": gt.element_id}
            for field_name, gt in document_ground_truth.items()
            if gt.element_id in chunk.element_texts
        }
        examples.append({"prompt": _build_prompt(chunk), "completion": json.dumps(completion)})
    return examples
