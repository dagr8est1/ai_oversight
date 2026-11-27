# Qwen3-4B LoRA Fine-Tuning Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an additive, local LoRA fine-tuning workflow for the project's text model, producing a new `qwen_local_lora` extractor backend and an `evaluate` command that honestly compares it against the existing `rules`/`qwen_local` backends, without changing the existing default workflow at all.

**Architecture:** Factor the chunking/prompt/merge logic already in `qwen_local.py` into a shared module so a new `qwen_local_lora.py` backend can reuse it with only its model-loading swapped (transformers → `mlx-lm`). A new `ground_truth.py` module and `tests/fixtures/ground_truth.json` fixture supply verified field values with source citations, which a new `finetune/dataset.py` turns into LoRA training examples (same prompt/completion shape the backend sees at inference) and a new `finetune/train.py` feeds to `mlx-lm`'s LoRA trainer. A new `evaluate` command diffs any backend's output against the ground truth fixture.

**Tech Stack:** Python 3.11+, existing stack (`pydantic`, `typer`), new optional `lora` extra (`mlx-lm`, Apple Silicon).

**Spec:** `docs/superpowers/specs/2026-11-27-qwen-lora-finetune-design.md`

## Global Constraints

- Must run fully locally on Apple Silicon with no discrete GPU and no paid API.
- `mlx-lm` is gated behind a new `lora` optional extra in `pyproject.toml` — never added to base `dependencies`.
- The main workflow (`parse`/`extract`/`batch` with the default `rules` backend) must behave exactly as today. `finetune build-dataset`, `finetune train`, and `evaluate` are separate, explicitly-invoked commands, never run as a side effect of `parse`/`extract`/`batch`. `qwen_local_lora` is only ever selected by an explicit `--backend qwen_local_lora`.
- Tests must never download or run a real model — mock `generate_fn`/model loading exactly as `tests/extractors/test_qwen_local.py` already does.
- `ground_truth.json` entries must trace to something verifiable in the actual source document — never copied from a prior run's output without checking it, and never fabricated.
- No existing test in the repo may change behavior or be deleted; `qwen_local.py`'s public `extract()` signature and behavior are unchanged after the refactor.

## Review Focus

- A `ground_truth.json` with no entry for a document (or a field within it) must not crash `finetune build-dataset` or `evaluate` — both must skip/report it as "no ground truth available," not a false mismatch. (Task 3, Task 7)
- A training chunk where no ground-truth field's citation falls inside it must still produce an example with an empty-object completion (`{}`), not be silently dropped — the model must learn correct abstention, not just positive matches. (Task 4)
- Invoking `extract --backend qwen_local_lora` before any adapter has ever been trained (`Settings.lora_adapter_path` unset and no default adapter on disk) must give a friendly, actionable error, not a raw `mlx_lm` file-not-found traceback. (Task 6)
- The `lora` extra not being installed must give the same friendly `ModelNotAvailableError`-style message pattern as the existing `llm` extra check, for every entry point that needs it (`finetune train`, `qwen_local_lora`). (Task 5, Task 6)
- `evaluate` run against a document whose extraction produced a `conflicting`/`ambiguous`/`needs_review` field (not just `extracted`) must still compare its value against ground truth where one exists, not treat every non-`extracted` status as an automatic mismatch report with no value shown. (Task 7)

---

### Task 1: `lora` extra and `Settings` fields

**Files:**
- Modify: `pyproject.toml` (optional-dependencies section)
- Modify: `src/ai_oversight/config.py`
- Modify: `tests/test_config.py`

**Interfaces:**
- Produces: `Settings.lora_base_model: str` (default `"mlx-community/Qwen3-4B-Instruct-2507-4bit"` — confirm this exact repo id exists on Hugging Face when implementing; adjust the default if it doesn't, keeping the same field name/type), `Settings.lora_adapter_path: Path | None` (default `None`), both resolvable from `AI_OVERSIGHT_LORA_BASE_MODEL` / `AI_OVERSIGHT_LORA_ADAPTER_PATH` env vars via `Settings.from_env()`.

- [ ] **Step 1: Write the failing tests** in `tests/test_config.py`

```python
def test_lora_defaults_require_no_env_vars(monkeypatch):
    monkeypatch.delenv("AI_OVERSIGHT_LORA_BASE_MODEL", raising=False)
    monkeypatch.delenv("AI_OVERSIGHT_LORA_ADAPTER_PATH", raising=False)

    settings = Settings.from_env()

    assert settings.lora_base_model == "mlx-community/Qwen3-4B-Instruct-2507-4bit"
    assert settings.lora_adapter_path is None


def test_lora_env_vars_override_defaults(monkeypatch):
    monkeypatch.setenv("AI_OVERSIGHT_LORA_BASE_MODEL", "some/other-mlx-model")
    monkeypatch.setenv("AI_OVERSIGHT_LORA_ADAPTER_PATH", "/tmp/adapter")

    settings = Settings.from_env()

    assert settings.lora_base_model == "some/other-mlx-model"
    assert settings.lora_adapter_path == Path("/tmp/adapter")
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_config.py -v`
Expected: FAIL — `Settings` has no `lora_base_model`/`lora_adapter_path` attribute.

- [ ] **Step 3: Add the fields to `Settings` and `pyproject.toml`**

In `config.py`: add `DEFAULT_LORA_BASE_MODEL = "mlx-community/Qwen3-4B-Instruct-2507-4bit"`, the two new `Settings` fields, and the matching two `if value := os.environ.get(...)` blocks in `from_env`, following the exact pattern the four existing fields already use. In `pyproject.toml`, add under `[project.optional-dependencies]`: `lora = ["mlx-lm>=0.19.0; platform_system == 'Darwin'"]` (confirm/adjust the version floor against what's current on PyPI when implementing).

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_config.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml src/ai_oversight/config.py tests/test_config.py
git commit -m "Add lora extra and Settings.lora_base_model/lora_adapter_path"
```

---

### Task 2: Extract shared local-LLM chunking/prompt/merge logic

**Files:**
- Create: `src/ai_oversight/extractors/_local_llm_shared.py`
- Modify: `src/ai_oversight/extractors/qwen_local.py`
- Test: `tests/extractors/test_qwen_local.py` (unchanged — this task must not require editing it; its passing, unmodified, is the proof the refactor changed nothing observable)

**Interfaces:**
- Produces (from `_local_llm_shared.py`, consumed by `qwen_local.py` now and `qwen_local_lora.py` in Task 6): `GenerateFn = Callable[[str], str]`, `MAX_ATTEMPTS = 2`, `MAX_ELEMENTS_PER_CHUNK = 5`, `class ModelNotAvailableError(RuntimeError)`, `class Chunk` (renamed from `_Chunk`, same fields), `class Candidate` (renamed from `_Candidate`, same fields), and `def extract_with_generate_fn(doc: ParsedDocument, generate_fn: GenerateFn) -> ExtractionResult` — the full body currently inside `qwen_local.extract()` from `candidates: dict[...] = defaultdict(list)` through the final `return ExtractionResult(...)`, unchanged. Every other helper currently in `qwen_local.py` (`_chunk_by_page`, `_full_page_chunks`, `_batched`, `_element_text`, `_build_prompt`, `_extract_chunk`, `_is_plausible_response`, `_parse_and_validate`, `_merge_candidates`, `_resolve_field_candidates`, `_second_pass_missing_fields`, `_build_single_field_prompt`, `_is_plausible_single_field_response`, `_parse_single_field_response`, `_extract_single_field`, `_field_with_no_candidates`, `_stable_key`, `_normalize_for_match`, `_build_evidence`, `_unpack_field_entry`, `_TABLE_MARKER`) moves verbatim into this module too, since `extract_with_generate_fn` calls them.

- [ ] **Step 1: Run the existing test suite to establish a passing baseline**

Run: `uv run pytest tests/extractors/test_qwen_local.py -v`
Expected: PASS (all existing tests, unmodified)

- [ ] **Step 2: Move the listed code into `_local_llm_shared.py`**

Copy every name listed above out of `qwen_local.py` into the new module, unchanged line-for-line except: drop the leading underscore from `_Chunk`/`_Candidate` (now `Chunk`/`Candidate`, since they're a shared cross-module interface, not file-private) and update their internal references accordingly; rename the body of `extract()` (everything after `generate_fn = generate_fn or _build_default_generate_fn(settings)`) into the new `extract_with_generate_fn(doc, generate_fn)` function. `qwen_local.py` keeps only: its imports, `extract()` (now just resolving `settings`/`generate_fn` and calling `extract_with_generate_fn`), and `_build_default_generate_fn` (the transformers-specific model loader, unchanged).

```python
# qwen_local.py, after the refactor
from ai_oversight.extractors._local_llm_shared import GenerateFn, ModelNotAvailableError, extract_with_generate_fn

def extract(
    doc: ParsedDocument,
    *,
    generate_fn: GenerateFn | None = None,
    settings: Settings | None = None,
) -> ExtractionResult:
    settings = settings or Settings.from_env()
    generate_fn = generate_fn or _build_default_generate_fn(settings)
    return extract_with_generate_fn(doc, generate_fn)
```

Any test in `test_qwen_local.py` that currently reaches into `qwen_local._element_text`, `qwen_local._build_default_generate_fn`, etc. via module-private access must still resolve: `_build_default_generate_fn` stays in `qwen_local.py`, but `_element_text` moved — update those two call sites in the test file to `from ai_oversight.extractors import _local_llm_shared` and call `_local_llm_shared._element_text(...)` (drop the leading underscore per the rename: `_local_llm_shared.element_text`... — keep the public helper names exactly as the moved code already spells them, only `Chunk`/`Candidate` lose their underscore; this is the one test-file edit this task makes, and it must be a reference-path change only, no assertion changes).

- [ ] **Step 3: Run the full test suite to verify nothing broke**

Run: `uv run pytest -q`
Expected: PASS, identical test count and names to Step 1's baseline plus the rest of the suite.

- [ ] **Step 4: Commit**

```bash
git add src/ai_oversight/extractors/_local_llm_shared.py src/ai_oversight/extractors/qwen_local.py tests/extractors/test_qwen_local.py
git commit -m "Extract shared local-LLM chunking/prompt/merge logic from qwen_local"
```

---

### Task 3: Ground-truth schema, loader, and fixture

**Files:**
- Create: `src/ai_oversight/ground_truth.py`
- Create: `tests/fixtures/ground_truth.json`
- Create: `tests/test_ground_truth.py`

**Interfaces:**
- Produces (consumed by Task 4 and Task 7): `class GroundTruthField(BaseModel)` with fields `value: Any`, `page_or_slide: int`, `element_id: str`; `def load_ground_truth(path: Path) -> dict[str, dict[str, GroundTruthField]]` — outer key is the document's `filename` (matching `ParsedDocument.filename`/`ExtractionResult.source_file`), inner key is a canonical field name from `CANONICAL_FIELDS`. A document or field missing from the file is simply absent from the returned dict (no `KeyError`, no placeholder entry) — callers use `.get()`.

- [ ] **Step 1: Write the failing test** in `tests/test_ground_truth.py`

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_ground_truth.py -v`
Expected: FAIL — `ai_oversight.ground_truth` does not exist.

- [ ] **Step 3: Implement `GroundTruthField` and `load_ground_truth` in `src/ai_oversight/ground_truth.py`**

`load_ground_truth` reads the JSON file, parses each inner value as `GroundTruthField(**entry)`, and returns the nested dict. No validation beyond pydantic's own (an unknown field name in the fixture is accepted here — Task 4/7 are where `CANONICAL_FIELDS` membership matters, not loading).

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_ground_truth.py -v`
Expected: PASS

- [ ] **Step 5: Author `tests/fixtures/ground_truth.json`**

Build ground-truth entries for the project's two primary sample documents (`Sample_Internal_AI_Oversight_Report.pdf`, `Sample_External_AI_Usage_Disclosure.pptx`), using this procedure rather than guessing:
1. Run `uv run python -m ai_oversight extract data/samples/Sample_Internal_AI_Oversight_Report.pdf --backend rules --out /tmp/internal_rules.json` (and the same for the external pptx). The `rules` backend is deterministic and non-ML; use its output's `value`, `evidence[0].element_id`, and `evidence[0].page_or_slide` for each of the 22 fields as your starting draft for that field's ground-truth entry.
2. Cross-check every field's value against `PLAN.md` §2's acceptance-check table (it already states the verified-correct value for 7 of the 22 fields on both documents) and, for the remaining fields, against the actual text of the source PDF/PPTX in `data/samples/` — do not accept a `rules`-backend value you have not independently confirmed appears in the source document.
3. Only include a field in the fixture once you've confirmed it this way; a field you can't confirm is simply left out of that document's entry (Task 4/7 both already handle a missing field gracefully per the Review Focus item above) rather than guessed.

- [ ] **Step 6: Commit**

```bash
git add src/ai_oversight/ground_truth.py tests/test_ground_truth.py tests/fixtures/ground_truth.json
git commit -m "Add ground-truth schema, loader, and fixture for the two primary samples"
```

---

### Task 4: `finetune/dataset.py` and `finetune build-dataset` CLI command

**Files:**
- Create: `src/ai_oversight/finetune/__init__.py` (empty)
- Create: `src/ai_oversight/finetune/dataset.py`
- Modify: `src/ai_oversight/cli.py`
- Test: `tests/finetune/test_dataset.py`
- Test: `tests/test_cli_finetune.py`
- Modify: `README.md` (new "Fine-tuning" section documenting `finetune build-dataset`)

**Interfaces:**
- Consumes: `Chunk` and chunking/prompt helpers from `_local_llm_shared` (Task 2) — specifically `_chunk_by_page(doc) -> list[Chunk]` and `_build_prompt(chunk) -> str`; `GroundTruthField`/`load_ground_truth` (Task 3).
- Produces: `def build_examples(doc: ParsedDocument, document_ground_truth: dict[str, GroundTruthField]) -> list[dict]` — one `{"prompt": str, "completion": str}` dict per chunk `_chunk_by_page` produces for that document. A chunk's completion is `json.dumps({field_name: {"value": gt.value, "element_id": gt.element_id} for field_name, gt in document_ground_truth.items() if gt.element_id in chunk.element_texts})` — `"{}"` when no ground-truth field's citation falls in that chunk.

- [ ] **Step 1: Write the failing test** in `tests/finetune/test_dataset.py`

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/finetune/test_dataset.py -v`
Expected: FAIL — module doesn't exist.

- [ ] **Step 3: Implement `build_examples` in `src/ai_oversight/finetune/dataset.py`**

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/finetune/test_dataset.py -v`
Expected: PASS

- [ ] **Step 5: Write the failing CLI test** in `tests/test_cli_finetune.py`

```python
def test_finetune_build_dataset_writes_jsonl(tmp_path):
    out = tmp_path / "train.jsonl"

    result = runner.invoke(app, [
        "finetune", "build-dataset",
        str(SAMPLE_PDF),
        "--ground-truth", str(Path(__file__).parent / "fixtures" / "ground_truth.json"),
        "--out", str(out),
    ])

    assert result.exit_code == 0, result.stdout
    lines = out.read_text().strip().splitlines()
    assert len(lines) > 0
    first = json.loads(lines[0])
    assert "prompt" in first and "completion" in first
```

- [ ] **Step 6: Run test to verify it fails**

Run: `uv run pytest tests/test_cli_finetune.py -v`
Expected: FAIL — no `finetune` command group.

- [ ] **Step 7: Add a `finetune` Typer sub-app to `cli.py` with a `build-dataset` command**

`build-dataset(documents: list[Path], ground_truth: Path = typer.Option(..., "--ground-truth"), out: Path = typer.Option(..., "--out"))`: parses each document (reuse `_parse_document`), loads ground truth via `load_ground_truth`, calls `build_examples(parsed, ground_truth_dict.get(document.name, {}))` per document, and writes one JSON object per line (JSONL) to `out`. Register the sub-app with `app.add_typer(finetune_app, name="finetune")`.

- [ ] **Step 8: Run test to verify it passes**

Run: `uv run pytest tests/test_cli_finetune.py -v`
Expected: PASS

- [ ] **Step 9: Document the command in README.md**, in a new "Fine-tuning (optional)" section, noting it's a separate, opt-in workflow that never runs as part of `parse`/`extract`/`batch`.

- [ ] **Step 10: Commit**

```bash
git add src/ai_oversight/finetune src/ai_oversight/cli.py tests/finetune tests/test_cli_finetune.py README.md
git commit -m "Add finetune dataset builder and build-dataset CLI command"
```

---

### Task 5: `finetune/train.py` and `finetune train` CLI command

**Files:**
- Create: `src/ai_oversight/finetune/train.py`
- Modify: `src/ai_oversight/cli.py`
- Test: `tests/finetune/test_train.py`
- Test: `tests/test_cli_finetune.py` (add to the file Task 4 created)
- Modify: `README.md` (extend the "Fine-tuning" section)

**Interfaces:**
- Consumes: `Settings.lora_base_model`, `Settings.cache_dir` (Task 1); `ModelNotAvailableError` (Task 2, re-exported or imported from `_local_llm_shared`).
- Produces: `def run_training(dataset_path: Path, *, settings: Settings | None = None, run_name: str = "default", train_fn: Callable[..., None] | None = None) -> Path` — raises `ModelNotAvailableError` if `mlx_lm` isn't importable; otherwise calls `train_fn` (defaulting to a thin wrapper around `mlx_lm`'s LoRA training entry point — confirm its exact current signature against installed `mlx-lm` docs when implementing, since the plan's authors have not pinned it) with the base model, dataset path, and an output adapter directory `settings.cache_dir / "lora_adapters" / run_name`; returns that path.

- [ ] **Step 1: Write the failing test** in `tests/finetune/test_train.py`

```python
def test_run_training_raises_friendly_error_when_lora_extra_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "mlx_lm", None)

    with pytest.raises(ModelNotAvailableError, match="lora"):
        run_training(Path("train.jsonl"))


def test_run_training_calls_train_fn_with_base_model_and_dataset_and_returns_adapter_path(tmp_path):
    recorded = {}

    def fake_train_fn(**kwargs):
        recorded.update(kwargs)

    settings = Settings(cache_dir=tmp_path)
    adapter_path = run_training(Path("train.jsonl"), settings=settings, run_name="t1", train_fn=fake_train_fn)

    assert adapter_path == tmp_path / "lora_adapters" / "t1"
    assert recorded["base_model"] == settings.lora_base_model
    assert recorded["dataset_path"] == Path("train.jsonl")
    assert recorded["adapter_path"] == adapter_path
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/finetune/test_train.py -v`
Expected: FAIL — module doesn't exist.

- [ ] **Step 3: Implement `run_training` in `src/ai_oversight/finetune/train.py`**

The real (non-test) `train_fn` default wraps `mlx_lm`'s LoRA training call; import it lazily inside `run_training` (not at module top level) so the `ModelNotAvailableError` test above works without `mlx-lm` installed, mirroring `qwen_local._build_default_generate_fn`'s `try: import ... except ImportError`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/finetune/test_train.py -v`
Expected: PASS

- [ ] **Step 5: Write the failing CLI test**, appended to `tests/test_cli_finetune.py`

```python
def test_finetune_train_reports_friendly_error_without_lora_extra(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "mlx_lm", None)
    dataset = tmp_path / "train.jsonl"
    dataset.write_text('{"prompt": "p", "completion": "{}"}\n')

    result = runner.invoke(app, ["finetune", "train", str(dataset)])

    assert result.exit_code == 1
    assert "lora" in result.stdout.lower()
```

- [ ] **Step 6: Run test to verify it fails**

Run: `uv run pytest tests/test_cli_finetune.py -v`
Expected: FAIL — no `train` command.

- [ ] **Step 7: Add a `train` command to the `finetune` sub-app in `cli.py`**

`train(dataset: Path = typer.Argument(...), run_name: str = typer.Option("default", "--run-name"))`: calls `run_training(dataset, run_name=run_name)`, catching `ModelNotAvailableError` the same way `extract`'s backend-failure path already does (print the friendly message to stderr, exit code 1), and on success echoes the returned adapter path.

- [ ] **Step 8: Run test to verify it passes**

Run: `uv run pytest tests/test_cli_finetune.py -v`
Expected: PASS

- [ ] **Step 9: Extend the README's "Fine-tuning" section** with the `finetune train` example and the `lora` extra install command (`uv sync --extra lora`).

- [ ] **Step 10: Commit**

```bash
git add src/ai_oversight/finetune/train.py src/ai_oversight/cli.py tests/finetune/test_train.py tests/test_cli_finetune.py README.md
git commit -m "Add finetune train wrapper and train CLI command"
```

---

### Task 6: `qwen_local_lora` extractor backend

**Files:**
- Create: `src/ai_oversight/extractors/qwen_local_lora.py`
- Modify: `src/ai_oversight/cli.py` (register in `_BACKENDS`)
- Test: `tests/extractors/test_qwen_local_lora.py`
- Test: `tests/test_cli_extract.py` (add one test)
- Modify: `README.md` (document `--backend qwen_local_lora`)

**Interfaces:**
- Consumes: `extract_with_generate_fn`, `GenerateFn`, `ModelNotAvailableError` from `_local_llm_shared` (Task 2); `Settings.lora_base_model`/`lora_adapter_path` (Task 1).
- Produces: `def extract(doc: ParsedDocument, *, generate_fn: GenerateFn | None = None, settings: Settings | None = None) -> ExtractionResult` — same public signature as `qwen_local.extract`, registered in `cli.py`'s `_BACKENDS["qwen_local_lora"]`.

- [ ] **Step 1: Write the failing tests** in `tests/extractors/test_qwen_local_lora.py`

```python
def test_extract_delegates_to_shared_orchestration_with_injected_generate_fn():
    def fake_generate(prompt: str) -> str:
        return '{"submission_id": {"value": "AI-1", "element_id": "page1.text0"}}'

    doc = _doc_with_one_page("01 / Submission ID\nAI-1")  # same helper pattern as test_qwen_local.py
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
    # reach mlx_lm.load at all with a None/bad path; fail fast instead
    import types
    monkeypatch.setitem(sys.modules, "mlx_lm", types.ModuleType("mlx_lm"))

    doc = _doc_with_one_page("some text")
    settings = Settings(lora_adapter_path=None)

    with pytest.raises(qwen_local_lora.ModelNotAvailableError, match="finetune train"):
        qwen_local_lora.extract(doc, settings=settings)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/extractors/test_qwen_local_lora.py -v`
Expected: FAIL — module doesn't exist.

- [ ] **Step 3: Implement `qwen_local_lora.py`**

`extract()` mirrors `qwen_local.extract()` exactly (resolve settings/generate_fn, delegate to `extract_with_generate_fn`). `_build_default_generate_fn(settings)`: raise `ModelNotAvailableError` if `mlx_lm` isn't importable (message mentions the `lora` extra and `uv sync --extra lora`, mirroring `qwen_local`'s `llm`-extra message) **or** if `settings.lora_adapter_path is None` (message says no adapter has been trained yet; points at `finetune train`) — check the adapter-path condition before attempting any `mlx_lm.load` call. Otherwise call `mlx_lm.load(settings.lora_base_model, adapter_path=str(settings.lora_adapter_path))` and build a `generate_fn` around `mlx_lm.generate` — confirm the exact current `mlx-lm` API for both calls when implementing (not pinned by this plan).

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/extractors/test_qwen_local_lora.py -v`
Expected: PASS

- [ ] **Step 5: Register the backend and add one CLI test**

Add `"qwen_local_lora": qwen_local_lora.extract` to `_BACKENDS` in `cli.py`. Append to `tests/test_cli_extract.py`:

```python
def test_extract_reports_backend_unsupported_error_for_a_typo_not_for_qwen_local_lora():
    # qwen_local_lora must appear in the supported-backends list cli.py
    # reports on an unknown --backend, proving it's actually registered
    result = runner.invoke(app, ["extract", str(SAMPLE_PDF), "--backend", "nope", "--out", "x.json"])
    assert "qwen_local_lora" in result.stdout
```

- [ ] **Step 6: Run full test suite**

Run: `uv run pytest -q`
Expected: PASS

- [ ] **Step 7: Document `--backend qwen_local_lora` in README.md**, next to the existing `qwen_local` documentation, noting it requires both the `lora` extra and a previously-trained adapter (`finetune train`).

- [ ] **Step 8: Commit**

```bash
git add src/ai_oversight/extractors/qwen_local_lora.py src/ai_oversight/cli.py tests/extractors/test_qwen_local_lora.py tests/test_cli_extract.py README.md
git commit -m "Add qwen_local_lora extractor backend"
```

---

### Task 7: `evaluate` command

**Files:**
- Create: `src/ai_oversight/evaluation.py`
- Modify: `src/ai_oversight/cli.py`
- Test: `tests/test_evaluation.py`
- Test: `tests/test_cli_evaluate.py`
- Modify: `README.md` (document `evaluate`)

**Interfaces:**
- Consumes: `load_ground_truth` (Task 3); `_BACKENDS` dict and `_parse_document` from `cli.py`; `ExtractionResult`/`FieldValue` (existing).
- Produces: `@dataclass class FieldComparison: field: str; extracted_value: Any; ground_truth_value: Any | None; match: bool | None` (`match` is `None` when there's no ground-truth entry for that field — distinct from `False`); `def compare_to_ground_truth(result: ExtractionResult, document_ground_truth: dict[str, GroundTruthField]) -> list[FieldComparison]`; `def format_report(results_by_backend: dict[str, list[FieldComparison]]) -> str` (plain text, one section per backend, with a summary line: matched/total among fields that *have* ground truth — fields with `match is None` are reported separately as "no ground truth available," never counted as a miss).

- [ ] **Step 1: Write the failing tests** in `tests/test_evaluation.py`

```python
def test_compare_to_ground_truth_matches_equal_values():
    result = ExtractionResult(
        document_id="x", source_file="x.pdf", extracted_at=datetime.now(UTC),
        fields={"submission_id": FieldValue(value="AI-1", status="extracted")},
    )
    gt = {"submission_id": GroundTruthField(value="AI-1", page_or_slide=1, element_id="e0")}

    comparisons = compare_to_ground_truth(result, gt)

    assert comparisons[0].match is True


def test_compare_to_ground_truth_reports_no_ground_truth_as_none_not_false():
    result = ExtractionResult(
        document_id="x", source_file="x.pdf", extracted_at=datetime.now(UTC),
        fields={"submission_id": FieldValue(value="AI-1", status="extracted")},
    )

    comparisons = compare_to_ground_truth(result, {})

    assert comparisons[0].match is None


def test_compare_to_ground_truth_compares_the_value_of_a_non_extracted_field_too():
    # a conflicting/ambiguous/needs_review field still carries a real value
    # worth comparing -- see FieldValue.confidence's own docstring on why
    # these statuses aren't treated as empty elsewhere in the codebase
    result = ExtractionResult(
        document_id="x", source_file="x.pdf", extracted_at=datetime.now(UTC),
        fields={"submission_id": FieldValue(value="AI-1", status="needs_review")},
    )
    gt = {"submission_id": GroundTruthField(value="AI-1", page_or_slide=1, element_id="e0")}

    comparisons = compare_to_ground_truth(result, gt)

    assert comparisons[0].match is True
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_evaluation.py -v`
Expected: FAIL — module doesn't exist.

- [ ] **Step 3: Implement `compare_to_ground_truth` and `format_report` in `src/ai_oversight/evaluation.py`**

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_evaluation.py -v`
Expected: PASS

- [ ] **Step 5: Write the failing CLI test** in `tests/test_cli_evaluate.py`

```python
def test_evaluate_runs_rules_backend_against_ground_truth_fixture():
    gt_path = Path(__file__).parent / "fixtures" / "ground_truth.json"

    result = runner.invoke(app, [
        "evaluate", str(SAMPLE_PDF),
        "--ground-truth", str(gt_path),
        "--backend", "rules",
    ])

    assert result.exit_code == 0, result.stdout
    assert "rules" in result.stdout
    assert "submission_id" in result.stdout
```

- [ ] **Step 6: Run test to verify it fails**

Run: `uv run pytest tests/test_cli_evaluate.py -v`
Expected: FAIL — no `evaluate` command.

- [ ] **Step 7: Add the `evaluate` command to `cli.py`**

`evaluate(documents: list[Path], ground_truth: Path = typer.Option(..., "--ground-truth"), backend: list[str] = typer.Option(["rules", "qwen_local", "qwen_local_lora"], "--backend"))`: for each requested backend present in `_BACKENDS`, parse+extract each document (skip a document/backend combination that fails, like `batch` already does, printing why), compare against `load_ground_truth(ground_truth).get(document.name, {})`, and print `format_report(...)`. A backend's model-not-available error (e.g. `qwen_local_lora` with no adapter trained yet) is caught and reported per-backend, not fatal to the whole command — honesty about a tiny eval sample belongs in the README, not the report, so no change needed there beyond what Step 9 adds.

- [ ] **Step 8: Run test to verify it passes**

Run: `uv run pytest tests/test_cli_evaluate.py -v`
Expected: PASS

- [ ] **Step 9: Document `evaluate` in README.md**, including the explicit caveat that with only two ground-truth documents, any reported delta between backends is anecdotal, not a validated accuracy claim.

- [ ] **Step 10: Run the full test suite and lint**

Run: `uv run pytest -q && uv run ruff check .`
Expected: PASS, no lint errors.

- [ ] **Step 11: Commit**

```bash
git add src/ai_oversight/evaluation.py src/ai_oversight/cli.py tests/test_evaluation.py tests/test_cli_evaluate.py README.md
git commit -m "Add evaluate command comparing backends against ground truth"
```
