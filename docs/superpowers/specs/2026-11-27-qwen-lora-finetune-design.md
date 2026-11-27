# LoRA fine-tuning for the local extraction model — Design

**Status:** Draft, pending approval
**Builds on:** `PLAN.md`'s existing Phase 0–4 pipeline (deterministic `rules` backend, `qwen_local` semantic backend on `Qwen/Qwen3-4B-Instruct-2507` via transformers, optional Granite Vision pass). PLAN.md explicitly deferred fine-tuning ("Do not spend time on ... fine-tuning before the extraction pipeline and evaluation work") — that prerequisite work is now done, so this is the next phase.

## Intent and why

A teammate (Nathan) proposed LoRA fine-tuning the local Qwen3-4B model on the team's own reviewed/verified extraction data, instead of relying on the general-purpose model, to improve accuracy and consistency on this project's specific document formats and field vocabulary. This design turns that idea into a concrete, local, additive extractor backend inside the existing `ai_oversight` pipeline.

## Goals

1. An end-to-end, fully local LoRA fine-tuning workflow for the project's text model (Qwen3-4B by default; the dataset/training/serving code must not hardcode the model name so another lightweight local model can be substituted later).
2. A new `qwen_local_lora` extractor backend, wired into the existing `extract`/`batch` CLI commands alongside `rules` and `qwen_local`, that loads the base model plus a trained LoRA adapter and extracts the 22 canonical fields.
3. A committed, machine-readable ground-truth fixture (`tests/fixtures/ground_truth.json`) giving verified canonical field values for the project's existing sample documents — filling a gap PLAN.md anticipated (hand-checked evaluation data) but never materialized as a structured file; today the hand-checked comparisons only exist as prose tables in `docs/design.html`.
4. A small evaluation step that reports `field_match_rate` (and per-field match against `ground_truth.json`) for `qwen_local_lora` side-by-side with `rules`/`qwen_local` on the same documents, so any before/after effect of fine-tuning is visible and honestly reported.

## Non-goals

- Not fine-tuning on real company/production documents in this pass. The project is explicitly scoped to fictional sample data (PLAN.md's own framing); this phase stays inside that scope. Pointing the pipeline at real verified documents later is a future step, not part of this design.
- Not building any cloud or remote-GPU training path. Training, like inference, must run locally on the author's Apple Silicon Mac.
- Not claiming a validated accuracy improvement. With only 6 sample documents total, any before/after delta is anecdotal. The deliverable is working tooling, evaluated honestly, not a performance claim.
- Not replacing or modifying the existing `rules` or `qwen_local` backends — `qwen_local_lora` is additive, selected via `--backend qwen_local_lora` like any other backend.

## Anti-goals (would make this a failure even if it "works")

- A fine-tune so overfit to a handful of memorized documents that it stops producing schema-valid JSON on anything else, or silently degrades compared to the untuned `qwen_local` backend without that being visible in the eval output.
- Fabricated or guessed "ground truth" values in `ground_truth.json`. Every value must trace back to something actually verifiable in the source PDF/PPTX, not to a prior run's output trusted at face value.
- Hardcoding the 6 current sample filenames into dataset-building or training code paths, making it awkward to later point the same tooling at a larger or real document set.

## Constraints

- Must run on Apple Silicon with no discrete GPU and no paid API, matching the rest of the project.
- New dependencies (training framework) must be gated behind an optional extra, the same pattern as `llm` and `vision` in `pyproject.toml` — never added to the base `dependencies` list.
- Must not break the existing `rules`, `qwen_local`, or `granite_vision` backends, their tests, or the existing CLI surface.
- The main extraction workflow (`parse`/`extract`/`batch` with their current default backend, `rules`) must behave exactly as it does today when fine-tuning isn't used. `finetune build-dataset`, `finetune train`, and `evaluate` are separate, explicitly-invoked commands — never run as a side effect of `parse`/`extract`/`batch`, and `qwen_local_lora` is only ever selected by an explicit `--backend qwen_local_lora`.
- Test suite must continue to never download or run a real model (existing tests mock `generate_fn`); the same discipline applies to any new training-pipeline tests.

## Approaches considered

1. **mlx-lm LoRA (chosen).** Train and serve via Apple's `mlx-lm`, which has built-in LoRA fine-tuning and is fast on Apple Silicon with no GPU. The project already chose the MLX ecosystem for its vision backend (`mlx-vlm`) for exactly this reason. The new `qwen_local_lora` backend becomes MLX-native end-to-end (separate inference path from the transformers-based `qwen_local`), gated behind a new `lora` extra.
2. **transformers + peft LoRA.** More directly shares code with the existing `qwen_local.py` (same transformers stack), but LoRA training on CPU/MPS through `transformers`/`peft` is markedly slower and pulls in the same heavy deps already gated behind `llm` without the Apple-Silicon speed benefit. Rejected.
3. **Cloud/remote GPU training.** Conflicts directly with the project's all-local constraint. Not considered further.

User confirmed approach 1 (mlx-lm) and the overall plan: build this as working, honestly-evaluated tooling on the existing small sample set, ready to point at more/real verified data later, rather than waiting for a larger dataset first.

## Decided design

- **New optional extra** in `pyproject.toml`: `lora = ["mlx-lm>=...; platform_system == 'Darwin'"]` (version pinned at implementation time), parallel to the existing `llm`/`vision` extras.
- **New package `src/ai_oversight/finetune/`:**
  - `dataset.py` — builds LoRA training/validation examples (prompt + expected JSON completion, matching `qwen_local.py`'s existing per-chunk prompt format) from parsed documents plus `ground_truth.json`. Takes a document directory and the ground-truth file as inputs; never hardcodes specific filenames.
  - `train.py` — thin wrapper that invokes `mlx-lm`'s LoRA training over the constructed dataset and writes the resulting adapter under `Settings.cache_dir / "lora_adapters" / <run_name>`.
- **New extractor `src/ai_oversight/extractors/qwen_local_lora.py`** — reuses `qwen_local.py`'s chunking, prompt-building, JSON-validation, and retry/merge logic (factor out the shared pieces rather than duplicating them); only its `generate_fn` differs, loading the base model + adapter via `mlx_lm.load(..., adapter_path=...)` and generating through `mlx_lm.generate`.
- **CLI additions** in `cli.py`: a `finetune` subcommand group (`build-dataset`, `train`), and `qwen_local_lora` added to the existing `_BACKENDS` dict so `extract --backend qwen_local_lora` and `batch --backend qwen_local_lora` work exactly like the existing backends.
- **`Settings`** gains `lora_adapter_path: Path | None`, resolvable from a new `AI_OVERSIGHT_LORA_ADAPTER_PATH` env var, defaulting to the most recent run under `cache_dir / "lora_adapters"` if unset.
- **`tests/fixtures/ground_truth.json`**: canonical field values for the project's 6 existing sample documents, assembled from PLAN.md §2's acceptance-check table and `docs/design.html`'s per-document field tables, each value re-verified against the actual source document (not just copied from a prior run's output). Each field entry carries a citation (`page_or_slide`, `element_id`) in addition to its value, mirroring the existing `Evidence`/`FieldValue` shape `qwen_local.py` already produces — this is what lets `dataset.py` map a document-level gold value down to the specific chunk that should emit it (and which `element_id` to cite), instead of guessing via text-matching heuristics.
- `Settings` gains a separate `lora_base_model: str` field (parallel to the existing `text_model`/`vision_model` split), defaulting to a pre-quantized MLX-community build of the same model family (e.g. an `mlx-community/Qwen3-4B-Instruct-2507-*` repo; exact repo/quantization pinned at implementation time) rather than converting the HF checkpoint on the fly — simpler, and consistent with how the project already gives each backend its own model identifier.
- **Evaluation**: a new, separate `evaluate` CLI command (not a change to `batch`/`csv_writer`/`html_report_writer`, which are built around one `ExtractionResult` per file for a single backend and stay that way). `evaluate` runs `rules`, `qwen_local`, and `qwen_local_lora` itself over the same documents, diffs each against `ground_truth.json`, and writes its own comparison report — keeping this additive and off the existing report writers' contract.

## Resolved during builder check (2026-11-27)

A fresh-agent builder check raised three questions before planning; each was settled by following conventions this project (or this design) already establishes, rather than needing a product decision:

1. **Per-chunk ground truth mapping** → gave `ground_truth.json` per-field citations (above), matching the `Evidence` shape the pipeline already uses everywhere else.
2. **Multi-backend evaluation shape** → new standalone `evaluate` command rather than reworking `batch`'s report writers, matching this design's own non-goal of staying additive.
3. **MLX base model identifier** → separate `Settings.lora_base_model`, matching the existing `text_model`/`vision_model` per-backend split.

## What's left to the builder

- Confirm `mlx-lm`'s current LoRA API and the exact JSONL/chat example format it expects — check current docs rather than assuming, since the API may have moved.
- Decide LoRA hyperparameters (rank, alpha, steps/epochs) empirically; with well under 10 documents, err toward minimal training (few steps, strong regularization) to avoid memorization, and say so plainly in any eval output.
- Do the actual field-by-field verification work building `ground_truth.json` against the real source PDFs/PPTXs, including the citation (page/element) for each field.
- Pin the exact `mlx-community` repo id (or decide local on-the-fly conversion is actually needed) for `lora_base_model`'s default.
- Follow the existing test pattern (`tests/extractors/test_qwen_local.py`'s mocked `generate_fn`) for `qwen_local_lora`'s tests; dataset-building tests can run for real since they touch no model.
- Decide whether `finetune train` shells out to an `mlx_lm` CLI entry point or calls its Python API directly — pick whichever the installed `mlx-lm` version supports more stably.
