from ai_oversight.config import Settings
from ai_oversight.extractors._local_llm_shared import (
    GenerateFn,
    ModelNotAvailableError,
    extract_with_generate_fn,
)
from ai_oversight.parsers.document_ir import ParsedDocument
from ai_oversight.schemas import ExtractionResult


def extract(
    doc: ParsedDocument,
    *,
    generate_fn: GenerateFn | None = None,
    settings: Settings | None = None,
) -> ExtractionResult:
    settings = settings or Settings.from_env()
    generate_fn = generate_fn or _build_default_generate_fn(settings)
    return extract_with_generate_fn(doc, generate_fn)


def _build_default_generate_fn(settings: Settings) -> GenerateFn:
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise ModelNotAvailableError(
            "qwen_local backend requires the 'llm' extra (transformers + torch). "
            "Install with `uv sync --extra llm`, then re-run. No model weights "
            "are downloaded unless this backend is actually invoked."
        ) from exc

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(settings.text_model, cache_dir=str(settings.cache_dir))
    model = AutoModelForCausalLM.from_pretrained(
        settings.text_model, cache_dir=str(settings.cache_dir), torch_dtype="auto"
    ).to(device)

    few_shot = [
        {
            "role": "user",
            "content": (
                'Excerpt (page/slide 1):\n[page1.text0] 03 / Application name: Example App\n\n'
                'Respond with ONLY a JSON object: {"field_name": {"value": ..., "element_id": "..."}}.'
            ),
        },
        {
            "role": "assistant",
            "content": '{"application_name": {"value": "Example App", "element_id": "page1.text0"}}',
        },
    ]

    def generate(prompt: str) -> str:
        messages = [*few_shot, {"role": "user", "content": prompt}]
        # return_dict=True: apply_chat_template with return_tensors="pt" gives
        # a BatchEncoding (input_ids + attention_mask), not a bare tensor, on
        # this transformers version -- model.generate needs **inputs, and the
        # prompt length for slicing the response comes from inputs["input_ids"].
        inputs = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
        ).to(device)
        with torch.no_grad():
            # the model's own bundled generation_config.json defaults to
            # do_sample=True, temperature=0.7 -- with no seed set, that makes
            # every call non-deterministic and occasionally lets it ramble
            # close to the token cap instead of a short, direct answer
            # (found via a real run: the identical pipeline against the
            # identical cache took 50 minutes once and ~3 minutes another
            # time). Greedy decoding is both deterministic and fast; a
            # single most-confident answer is what structured extraction
            # wants anyway, not sampled diversity.
            output_ids = model.generate(**inputs, max_new_tokens=1024, do_sample=False)
        prompt_length = inputs["input_ids"].shape[1]
        return tokenizer.decode(output_ids[0][prompt_length:], skip_special_tokens=True)

    return generate
