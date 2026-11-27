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
    return extract_with_generate_fn(doc, generate_fn, method="qwen_local_lora")


def _build_default_generate_fn(settings: Settings) -> GenerateFn:
    try:
        import mlx_lm
    except ImportError as exc:
        raise ModelNotAvailableError(
            "qwen_local_lora backend requires the 'lora' extra (mlx-lm, Apple "
            "Silicon only). Install with `uv sync --extra lora`, then re-run."
        ) from exc

    # Checked before any attempt to load a model: with no adapter trained
    # yet, `settings.lora_adapter_path` is None, and `mlx_lm.load` has no
    # sensible behavior to fall back to for a None/missing adapter path --
    # fail fast with a message that points at how to produce one, rather
    # than letting a confusing load-time error surface instead.
    if settings.lora_adapter_path is None:
        raise ModelNotAvailableError(
            "qwen_local_lora backend has no LoRA adapter configured "
            "(settings.lora_adapter_path is unset). Train one first with "
            "`finetune train`, then point AI_OVERSIGHT_LORA_ADAPTER_PATH at "
            "the resulting adapter directory."
        )

    # A configured-but-stale/wrong path would otherwise go straight to
    # `mlx_lm.load` below and raise whatever raw error mlx-lm gives for a
    # missing adapter directory, instead of this backend's friendly-error
    # convention -- checked here so both "never trained" and "trained
    # somewhere else / since deleted" fail the same clear way.
    if not settings.lora_adapter_path.exists():
        raise ModelNotAvailableError(
            f"qwen_local_lora backend's configured LoRA adapter path "
            f"{settings.lora_adapter_path} does not exist. Train one first "
            "with `finetune train`, then point AI_OVERSIGHT_LORA_ADAPTER_PATH "
            "at the resulting adapter directory."
        )

    # Best-effort, UNVERIFIED against an installed mlx-lm (the 'lora' extra
    # isn't installed in this dev environment -- confirm this against the
    # installed mlx-lm's actual docs/API before relying on it). `load`
    # returns (model, tokenizer) and accepts an `adapter_path` kwarg to
    # fuse a trained LoRA adapter onto the base model; `generate` takes
    # the loaded model/tokenizer plus a prompt string and returns the
    # completion text.
    model, tokenizer = mlx_lm.load(settings.lora_base_model, adapter_path=str(settings.lora_adapter_path))

    def generate(prompt: str) -> str:
        messages = [{"role": "user", "content": prompt}]
        formatted_prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True)
        return mlx_lm.generate(model, tokenizer, prompt=formatted_prompt, max_tokens=1024)

    return generate
