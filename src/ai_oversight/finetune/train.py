"""Thin, dependency-injectable wrapper around `mlx-lm`'s LoRA training entry
point. `mlx-lm` (the 'lora' extra) is Apple-Silicon-only and not a hard
dependency of this package, so the real training call is imported lazily --
inside `run_training`, not at module import time -- mirroring
`qwen_local._build_default_generate_fn`'s `try: import ... except ImportError`
pattern. That keeps this module importable, and lets tests exercise the
"extra not installed" path, without `mlx-lm` ever being installed.
"""

import types
from collections.abc import Callable
from pathlib import Path

from ai_oversight.config import Settings
from ai_oversight.extractors._local_llm_shared import ModelNotAvailableError

TrainFn = Callable[..., None]


def run_training(
    dataset_path: Path,
    *,
    settings: Settings | None = None,
    run_name: str = "default",
    train_fn: TrainFn | None = None,
) -> Path:
    """Fine-tune `settings.lora_base_model` with LoRA against the JSONL
    examples at `dataset_path` (as produced by `finetune build-dataset`),
    writing the resulting adapter under
    `settings.cache_dir / "lora_adapters" / run_name` and returning that
    path. Raises `ModelNotAvailableError` if `mlx_lm` isn't importable and
    no `train_fn` was injected."""
    settings = settings or Settings.from_env()
    train_fn = train_fn or _build_default_train_fn()
    adapter_path = settings.cache_dir / "lora_adapters" / run_name

    train_fn(base_model=settings.lora_base_model, dataset_path=dataset_path, adapter_path=adapter_path)

    return adapter_path


def _build_default_train_fn() -> TrainFn:
    try:
        import mlx_lm.lora  # noqa: F401
    except ImportError as exc:
        raise ModelNotAvailableError(
            "LoRA fine-tuning requires the 'lora' extra (mlx-lm, Apple Silicon "
            "only). Install with `uv sync --extra lora`, then re-run."
        ) from exc

    def train(*, base_model: str, dataset_path: Path, adapter_path: Path) -> None:
        # Best-effort, UNVERIFIED against an installed mlx-lm (the 'lora'
        # extra isn't installed in this dev environment -- confirm this
        # against the installed mlx-lm's actual CLI/docs before relying on
        # it). mlx_lm.lora has no standalone `train(dataset_path, ...)`
        # entry point: `run(args)` loads the base model and dataset itself
        # from a `types.SimpleNamespace` shaped like its CONFIG_DEFAULTS,
        # and `args.data` must be a *directory* containing
        # train.jsonl/valid.jsonl (not a single file path) -- so
        # `dataset_path.parent` is passed as that directory, which assumes
        # `dataset_path` is named `train.jsonl`.
        from mlx_lm.lora import CONFIG_DEFAULTS, run

        adapter_path.mkdir(parents=True, exist_ok=True)
        args = types.SimpleNamespace(
            **{
                **CONFIG_DEFAULTS,
                "model": base_model,
                "data": str(dataset_path.parent),
                "adapter_path": str(adapter_path),
                "train": True,
            }
        )
        run(args)

    return train
