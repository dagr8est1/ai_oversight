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

# mlx-lm's unmodified CONFIG_DEFAULTS (1000 iterations at batch size 4, per
# the current mlx-lm source) assumes a dataset far larger than what
# `finetune build-dataset` produces from a couple of sample documents (on
# the order of a few dozen examples) -- 1000 iterations over ~46 examples at
# batch size 4 is roughly 85 epochs, which risks memorizing the training set
# outright rather than learning a generalizable pattern. A few dozen
# iterations is already many passes over a dataset this size; this default
# is deliberately small, and `--iters` lets a user with a bigger dataset
# raise it.
DEFAULT_ITERS = 40


def run_training(
    dataset_path: Path,
    *,
    settings: Settings | None = None,
    run_name: str = "default",
    iters: int = DEFAULT_ITERS,
    train_fn: TrainFn | None = None,
) -> Path:
    """Fine-tune `settings.lora_base_model` with LoRA against the JSONL
    examples at `dataset_path` (as produced by `finetune build-dataset`,
    which also writes a sibling valid.jsonl mlx-lm requires), writing the
    resulting adapter under `settings.cache_dir / "lora_adapters" / run_name`
    and returning that path. Raises `ModelNotAvailableError` if `mlx_lm`
    isn't importable and no `train_fn` was injected, or if `dataset_path`/its
    sibling valid.jsonl don't exist."""
    settings = settings or Settings.from_env()
    train_fn = train_fn or _build_default_train_fn()
    _check_dataset_layout(dataset_path)
    adapter_path = settings.cache_dir / "lora_adapters" / run_name

    train_fn(
        base_model=settings.lora_base_model,
        dataset_path=dataset_path,
        adapter_path=adapter_path,
        iters=iters,
    )

    return adapter_path


def _check_dataset_layout(dataset_path: Path) -> None:
    """Recent `mlx-lm` versions require a valid.jsonl file alongside
    train.jsonl in the same data directory, or training fails outright --
    checked here, before any real `mlx_lm` call, so a missing dataset or
    missing valid.jsonl sibling surfaces as a clear, actionable error
    instead of a raw mlx-lm traceback (or worse, a raw FileNotFoundError
    from deep inside its data loading) partway through training."""
    if not dataset_path.exists():
        raise ModelNotAvailableError(f"training dataset {dataset_path} does not exist.")
    valid_path = dataset_path.parent / "valid.jsonl"
    if not valid_path.exists():
        raise ModelNotAvailableError(
            f"{valid_path} is missing -- mlx-lm requires a valid.jsonl file "
            f"alongside {dataset_path.name} in the same directory. Regenerate "
            "both together with `finetune build-dataset`, which writes "
            "train.jsonl and valid.jsonl as a pair."
        )


def _build_default_train_fn() -> TrainFn:
    try:
        import mlx_lm.lora  # noqa: F401
    except ImportError as exc:
        raise ModelNotAvailableError(
            "LoRA fine-tuning requires the 'lora' extra (mlx-lm, Apple Silicon "
            "only). Install with `uv sync --extra lora`, then re-run."
        ) from exc

    def train(*, base_model: str, dataset_path: Path, adapter_path: Path, iters: int = DEFAULT_ITERS) -> None:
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
                # CONFIG_DEFAULTS' own 1000 -- see DEFAULT_ITERS' comment on
                # why that's wildly oversized for this project's tiny
                # datasets -- is overridden here with whatever `run_training`
                # was given (DEFAULT_ITERS unless the caller raised it).
                "iters": iters,
            }
        )
        run(args)

    return train
