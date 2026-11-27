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
#
# That reasoning assumed CONFIG_DEFAULTS' own batch_size=4 -- but the real
# default train_fn below overrides batch_size to 1 (a real Metal
# "Insufficient Memory" failure on a 16GB Mac forced that, see its own
# comment), so the *same* iters value now covers 4x fewer examples per
# epoch-equivalent. Confirmed by a real end-to-end run: iters=40 at
# batch_size=1 (~1 pass over 37 examples) scored only 7/22 against ground
# truth, clearly under-trained rather than at risk of memorizing. 160
# (iters * batch_size == the same ~4-pass budget the original 40/4 gave)
# restores that intended exposure at the smaller batch size.
DEFAULT_ITERS = 160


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
        # Verified against an installed mlx-lm 0.32.2: mlx_lm.lora has no
        # standalone `train(dataset_path, ...)` entry point -- `run(args)`
        # loads the base model and dataset itself from a
        # `types.SimpleNamespace` shaped like its CONFIG_DEFAULTS, and
        # `args.data` must be a *directory* containing train.jsonl/valid.jsonl
        # (not a single file path) -- so `dataset_path.parent` is passed as
        # that directory, which assumes `dataset_path` is named `train.jsonl`.
        # `load_local_dataset`/`create_dataset` (mlx_lm.tuner.datasets) confirm
        # the on-disk layout and the {"prompt": ..., "completion": ...} example
        # shape this project's dataset builder already produces match exactly.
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
                # CONFIG_DEFAULTS' own batch_size=4 + grad_checkpoint=False
                # caused a real Metal "Insufficient Memory" failure partway
                # through training a 4B model on a 16GB Mac -- exactly the
                # hardware PLAN.md's own portability section targets ("No
                # assumption that a Mac has at least 16 GB unified memory").
                # batch_size=1 plus gradient checkpointing (recomputing
                # activations during the backward pass instead of keeping
                # them all resident) trades some training speed for enough
                # headroom to fit a 4B model's LoRA fine-tune in that budget.
                "batch_size": 1,
                "grad_checkpoint": True,
            }
        )
        run(args)

    return train
