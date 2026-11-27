# ai_oversight

Local, open-source prototype for extracting a standardized set of fields from
AI-governance reports (PDF/PPTX). Fictional sample data only; not tied to any
real organization's workflow or reporting standard. See [PLAN.md](PLAN.md) for
the full design and phased roadmap.

## Setup

```bash
just venv
```

That installs the base project only — enough for `parse` and the
deterministic `rules` backend, which never download or run a model. The two
optional model extras pull in `transformers`/`torch` (and `mlx-vlm` on Apple
Silicon) and are each a separate install, since they're large and not needed
unless you're using that specific feature:

```bash
uv sync --extra llm     # Qwen3-4B-Instruct-2507 (the qwen_local backend)
uv sync --extra vision  # Granite Vision 4.1 4B (--vision chart/table recovery)
uv sync --extra llm --extra vision   # both, e.g. for `--backend qwen_local --vision`
```

Neither command downloads the model weights itself — installing an extra
only adds the Python packages needed to run that model. The actual model
(several GB) is fetched from Hugging Face automatically the first time the
code calls it (`from_pretrained`/`mlx_vlm.load`, on the first `extract`,
`vision`, or `batch` command that needs it) and then cached locally for
every run after that; no manual download step and no credentials required.

## Development

```bash
just test   # uv run pytest
just lint   # uv run ruff check .
```

## CLI

Parse a report into the intermediate representation (IR) JSON. This step is
fully deterministic and never downloads or runs a model:

```bash
uv run python -m ai_oversight parse data/samples/Sample_Internal_AI_Oversight_Report.pdf --out outputs/internal.ir.json
uv run python -m ai_oversight parse data/samples/Sample_External_AI_Usage_Disclosure.pptx --out outputs/external.ir.json
uv run python -m ai_oversight --version
```

Extract the 22 canonical fields (plus metrics/incidents/review flags) from the
IR. The default `rules` backend is deterministic and downloads nothing; it
maps each document's own numbered field inventory directly to the canonical
schema. Writes `<out>` and a `<out>.review.md` human-readable summary:

```bash
uv run python -m ai_oversight extract data/samples/Sample_Internal_AI_Oversight_Report.pdf --out outputs/internal.json
uv run python -m ai_oversight extract data/samples/Sample_External_AI_Usage_Disclosure.pptx --out outputs/external.json
```

The `qwen_local` backend instead prompts `Qwen/Qwen3-4B-Instruct-2507` per
page/slide for semantic field mapping, with a validate-then-retry loop against
the schema (falls back to `needs_review` rather than fabricating a value) and
conflict detection across chunks. It requires the `llm` extra and downloads
the model on first use — nothing is fetched by the test suite:

```bash
uv sync --extra llm
uv run python -m ai_oversight extract data/samples/Sample_Internal_AI_Oversight_Report.pdf --backend qwen_local --out outputs/internal.qwen.json
```

The `qwen_local_lora` backend runs the same orchestration (chunking,
validate-then-retry, conflict detection, second pass) but via `mlx-lm`
instead of `transformers`, loading `settings.lora_base_model` fused with a
previously fine-tuned LoRA adapter (see "Fine-tuning (optional)" below) —
it never falls back to the unfine-tuned base model. It requires both the
`lora` extra (Apple Silicon only) *and* an adapter already trained with
`finetune train`; without either, it exits with a friendly error rather
than a raw traceback:

```bash
uv sync --extra lora
AI_OVERSIGHT_LORA_ADAPTER_PATH=~/.cache/ai_oversight/lora_adapters/my-run \
  uv run python -m ai_oversight extract data/samples/Sample_Internal_AI_Oversight_Report.pdf --backend qwen_local_lora --out outputs/internal.qwen_lora.json
```

Add `--vision` to recover chart/table content Phase 1 could only flag (e.g.
the PDF's vector-drawn monthly performance chart, or a fully-scanned page),
using `ibm-granite/granite-vision-4.1-4b` via `<chart2csv>`/`<tables_json>`.
Vision runs *before* the text backend, not after: its recovered content is
converted into ordinary IR elements (a `chart` element for chart2csv, a
`key_value` element per row for a 2-column table, a `table` element for a
wider one) and merged into the document, so `rules` or `qwen_local` picks it
up through their normal processing — a recovered chart feeds the same
conflict check a native chart does, and a recovered label/value pair gets
mapped to a canonical field by whichever backend is semantically capable of
it. `rules` only matches by numbered `field_id`, so it ignores vision-derived
elements (they have none); `--backend qwen_local --vision` is what actually
maps vision-recovered, arbitrarily-worded labels (e.g. "APPLICATION ID",
"SUBMITTING FIRM") to the 22 canonical fields. The raw recovered content is
also retained in full on `vision_observations`, independent of whether
anything maps to a field. Native chart/table data (e.g. the PPTX's slide-5
chart) never needs vision — Phase 1 already extracted it exactly. Requires
the `vision` extra; without it, `--vision` degrades to an extraction warning
rather than failing the whole command, so it's safe to try on a constrained
Mac:

```bash
uv sync --extra vision
uv run python -m ai_oversight extract data/samples/Sample_Internal_AI_Oversight_Report.pdf --vision --out outputs/internal.vision.json

# the combination that maps vision-recovered labels to the 22 fields:
uv sync --extra llm --extra vision
uv run python -m ai_oversight extract data/samples/Vision_Required_Internal_AI_Risk_Report.pdf --backend qwen_local --vision --out outputs/internal.vision_qwen.json
```

The vision pass (loading an ~8GB model, running inference per page/shape) is
by far the slowest step, and it's deterministic given the same model and
input — rerunning it on every attempt while iterating on how its output gets
*mapped* to fields (prompt wording, element conversion) wastes most of that
time. `vision` runs only the vision pass and saves its raw observations
(plain JSON, the same `VisionObservation` shape used everywhere else in this
project); `extract --vision-cache` then reuses that file and never touches
the vision model at all, so the fast text-backend step can be rerun as many
times as needed:

```bash
uv run python -m ai_oversight vision data/samples/Vision_Required_Internal_AI_Risk_Report.pdf --out outputs/internal.vision_observations.json
uv run python -m ai_oversight extract data/samples/Vision_Required_Internal_AI_Risk_Report.pdf --backend qwen_local --vision-cache outputs/internal.vision_observations.json --out outputs/internal.vision_qwen.json
```

Run the pipeline over several documents at once with `batch`, combined into
one report: one row per (file, field), with that field's status, value, and
confidence. Written as CSV, or as a styled HTML report when `--out` ends in
`.html` — no extra flag needed. A file that fails to parse or extract is
reported and skipped rather than aborting the whole batch:

```bash
uv run python -m ai_oversight batch data/samples/Sample_Internal_AI_Oversight_Report.pdf data/samples/Sample_External_AI_Usage_Disclosure.pptx --backend qwen_local --vision --out outputs/report.html
```

Every row also carries that document's `field_match_rate` — the fraction of
the 22 canonical fields that resolved to *any* non-null value, not only a
confident `extracted` match (a `needs_review`/`ambiguous`/`conflicting` field
with a real value still counts as matched; only a field with no value at all
counts as unmatched). With `--vision`, every row also carries that document's
`vision_integrity` rating (`pass`/`review`/`fail`), a success rate, and any
Granite Vision data-loss notes — surfaced as `field_match_rate`/`vision_rating`/`vision_success_rate`/`vision_data_loss`
CSV columns, or as a field-match-rate line plus a pass/review/fail callout
under each file's heading in the HTML report.

## Configuration

All settings are environment variables; defaults require no credentials and
no network access:

| Variable | Default | Purpose |
|---|---|---|
| `AI_OVERSIGHT_CACHE_DIR` | `~/.cache/ai_oversight` | Local model/cache directory |
| `AI_OVERSIGHT_TEXT_MODEL` | `Qwen/Qwen3-4B-Instruct-2507` | Phase 2 local text extraction model |
| `AI_OVERSIGHT_VISION_MODEL` | `ibm-granite/granite-vision-4.1-4b` | Phase 3 optional vision model |
| `AI_OVERSIGHT_VISION_ENABLED` | `false` | Opt in to vision extraction (Phase 3) |
| `AI_OVERSIGHT_LORA_BASE_MODEL` | `mlx-community/Qwen3-4B-Instruct-2507-4bit` | `qwen_local_lora`/`finetune train`'s MLX base model |
| `AI_OVERSIGHT_LORA_ADAPTER_PATH` | unset | Trained LoRA adapter directory for `qwen_local_lora` (see "Fine-tuning (optional)") |

## Fine-tuning (optional)

A separate, opt-in workflow — unrelated to, and never run as part of,
`parse`, `extract`, or `batch` — that builds a LoRA training dataset and
fine-tunes `lora_base_model` with it (a separate, LoRA-fine-tunable MLX
build, used only by the `qwen_local_lora` backend — *not* `qwen_local`'s own
underlying model; `qwen_local` always uses its unfine-tuned base model, see
above). `finetune build-dataset` turns one or more parsed documents plus a
hand-verified ground-truth fixture into a pair of JSONL files of
`{"prompt": ..., "completion": ...}` training examples — `train.jsonl` and
a sibling `valid.jsonl` (an ~80/20 split of the built examples; mlx-lm
requires both to be present): one example per chunk `qwen_local` would send
to the model at inference time, labeled with exactly the ground-truth
fields whose citation falls inside that chunk (an empty `{}` completion for
a chunk with no matching ground truth, so the model also learns what a
non-match looks like). A document with no ground-truth entries at all is
reported and skipped rather than producing all-empty completions for every
one of its chunks, which would actively teach the model to abstain on a
document that might have real field values:

```bash
uv run python -m ai_oversight finetune build-dataset \
  data/samples/Sample_Internal_AI_Oversight_Report.pdf \
  --ground-truth tests/fixtures/ground_truth.json \
  --out outputs/train.jsonl
```

`--ground-truth` takes a fixture keyed by filename then canonical field name
(see `tests/fixtures/ground_truth.json`). This command only produces the
dataset (`outputs/train.jsonl` and `outputs/valid.jsonl`) — it does not
train an adapter.

`finetune train` then fine-tunes `settings.lora_base_model` with LoRA
against that dataset directory, via `mlx-lm`. This requires the `lora` extra
(Apple Silicon only — `mlx-lm` is not installed by default):

```bash
uv sync --extra lora

uv run python -m ai_oversight finetune train outputs/train.jsonl --run-name my-run
```

The resulting adapter is written to
`<cache_dir>/lora_adapters/<run-name>` (printed on success — with the
default `AI_OVERSIGHT_CACHE_DIR`, `~/.cache/ai_oversight/lora_adapters/<run-name>`).
Point the `qwen_local_lora` backend at it via `AI_OVERSIGHT_LORA_ADAPTER_PATH`.
Without the `lora` extra installed, or if `outputs/valid.jsonl` is missing,
`finetune train` exits with a friendly error instead of a raw traceback.
Training runs for `--iters` iterations (a small default, sized for the tiny
datasets this workflow typically produces — raise it for a bigger dataset).

## `evaluate` (optional)

A read-only analysis command: it runs one or more backends over one or more
documents and diffs each backend's output against the same hand-verified
ground-truth fixture `finetune build-dataset` uses, reporting per-field
matches/mismatches per backend. It never writes a report file and never
touches `batch`'s CSV/HTML output (those stay built around one
`ExtractionResult` per file for a single backend):

```bash
uv run python -m ai_oversight evaluate \
  data/samples/Sample_Internal_AI_Oversight_Report.pdf \
  data/samples/Sample_External_AI_Usage_Disclosure.pptx \
  --ground-truth tests/fixtures/ground_truth.json \
  --backend rules --backend qwen_local
```

`--backend` may be repeated to compare several backends in one run; it
defaults to all three (`rules`, `qwen_local`, `qwen_local_lora`). A field with
no entry in the ground-truth fixture is reported separately as "no ground
truth available" and never counted toward the matched/total summary line —
it's distinct from a confirmed mismatch, not a miss. A document/backend
combination that fails to parse or extract (e.g. `qwen_local_lora` with no
adapter trained yet) is reported and skipped, same as `batch`, rather than
aborting the whole command.

**Caveat:** the ground-truth fixture currently covers only the two primary
sample documents — the same two documents the "Fine-tuning (optional)"
example above builds the training dataset from. Evaluating a fine-tuned
`qwen_local_lora` adapter on documents it was trained on doesn't demonstrate
generalization: a good score in that setup measures memorization of the
training data, not accuracy on anything new. Any delta `evaluate` reports
between backends (e.g. "rules matched 22/22, qwen_local matched 20/22") is
anecdotal evidence from two
documents, not a statistically validated accuracy claim — treat it as a
smoke test and a debugging aid, not as grounds to pick one backend over
another in production.

## Known limitations (Phase 3 — vision extraction)

- Verified end-to-end with the real `ibm-granite/granite-vision-4.1-4b`
  model (not just an injected fake vision call) against the two
  `Vision_Required_*` sample fixtures: real recovered table/chart content
  from both a fully-scanned PDF and a PPTX with picture-only slides. The
  `qwen_local` + `--vision` combination was also verified end-to-end this
  way, mapping recovered labels like "APPLICATION ID" to `submission_id`.
- A scanned PDF page's `tables_json` response can be long enough that
  Granite stops generating before finishing the JSON — confirmed not a
  token-budget issue (raising the output-token cap reproduced identical
  truncated output), and generation here is deterministic, so retrying the
  identical call changes nothing. A lossy whole-page result now triggers one
  retry, splitting the page into top/bottom halves and querying each
  separately. This is single-level only, not recursive: a half that's still
  lossy after the split is accepted and reported as-is via
  `vision_integrity` rather than being split further.
- `--vision` without `--backend qwen_local` recovers content into
  `vision_observations` and (for chart2csv) `metrics`, but `rules` has no
  way to map an arbitrarily-worded recovered label to a canonical field
  (it only matches by numbered `field_id`) — the 22 `fields` stay as
  whatever `rules` found natively, which is often nothing on a fully
  scanned/picture-only document.
- PDF chart cropping renders the gridline-cluster's own bounding box (plus a
  margin) at 2x zoom, not the whole page; it does not yet try multiple crop
  sizes if the model misreads a cramped legend or axis label.
- A PPTX picture shape is always routed to `<tables_json>`, never
  `<chart2csv>` — there's no signal in a bare picture shape to tell which
  task fits, and neither original sample contains one (only the
  `Vision_Required_*` fixtures and the unit tests do).
- Vision-recovered metrics are cross-checked only against the single
  already-extracted narrative value for `model_performance`, not against the
  chart's own native data labels when present as text (e.g. the PDF page 3's
  axis values, already captured as plain text in Phase 1) — a source-first
  three-way check (native labels, narrative, vision) is not yet implemented.
- The chart2csv-to-chart-element conversion picks the "latest" period by row
  order (via the same `collect_metrics`/`detect_performance_conflicts` both
  backends already use for native charts), not by parsing and sorting the
  period column — a model that returns rows out of chronological order would
  pick the wrong "latest" value for conflict comparison.
- Vision-derived metrics aren't flagged as estimates in their own right
  (PLAN.md Section 9 asks to treat them as such) — they're only flagged
  indirectly, via a conflict, if they disagree with the narrative.
- A wide (>2-column) recovered table becomes one generic `table` element
  (e.g. an incident or control list) that `qwen_local` sees as context but
  doesn't map cell-by-cell to a field; only 2-column label/value tables get
  mapped as individual canonical-field candidates.
- `normalize_risk_rating`'s inherent/residual capture can still cross a
  clause boundary on unusual wording (e.g. "Inherent rating TBD; residual
  rating MEDIUM. Prior residual LOW" misreads which value is inherent vs.
  residual) — the whitelist fix closed the original bug (capturing a
  non-rating word) but not this narrower one; neither real sample's wording
  triggers it.

## Known limitations (Phase 2 — semantic extraction)

- The `rules` backend maps a canonical field only when the source document
  used the same "NN / Label" numbered-inventory convention as the two
  samples; a differently structured report would need the `qwen_local`
  backend (or a new rules heuristic) instead.
- Conflict detection between a narrative field and a chart compares the
  chart's *last* period's value against the narrative value — it does not
  check every historical period for a mismatch.
- `incidents` is only populated from PPTX aligned-textbox table rows whose
  first cell looks like a short date (e.g. "Sep 07"); PDF incident narratives
  stay as the `incident_history` field's free text (see the PDF-table
  limitation below).
- `qwen_local`'s retry loop re-prompts on invalid JSON but does not yet use
  constrained decoding (e.g. `outlines`); if retries prove unreliable in
  practice, that is the next thing to add, per PLAN.md Section 3.

## Known limitations (Phase 1 — deterministic parsing only)

- No OCR: a scanned/image-only page produces a `no text layer` warning rather
  than fabricated text.
- Raster images (PDF or PPTX) are flagged in `warnings`, not parsed — their
  content (e.g. a chart screenshot) is not extracted in Phase 1.
- PDF vector-drawn charts (e.g. the sample's monthly performance line chart)
  are flagged with a warning; their numeric series are not reconstructed.
  The chart's own text labels (axis ticks, categories) are still captured as
  plain text elements, since PDF charts are source-first: recover what the
  text layer already gives before ever reaching for a vision model.
- PDF tables (e.g. the sample's validation-results table) are captured as
  plain text blocks, not structured rows/cells. Reconstructing them is
  deferred to the optional `docling` extra (`pip install .[docling]`), which
  is declared but not yet wired up — no code depends on it today.
- PPTX aligned-textbox rows without a numeric field ID (e.g. a risk register
  or incident table) are captured as a `table` element's `cells`, keeping the
  row grouping instead of scattering it into disconnected text elements.
