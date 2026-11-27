import json
from pathlib import Path

import typer

import ai_oversight
from ai_oversight.config import Settings
from ai_oversight.evaluation import FieldComparison, compare_to_ground_truth, format_report
from ai_oversight.extractors import granite_vision, qwen_local, qwen_local_lora, rules
from ai_oversight.finetune.dataset import build_examples
from ai_oversight.finetune.train import DEFAULT_ITERS, run_training
from ai_oversight.ground_truth import load_ground_truth
from ai_oversight.parsers import pdf_parser, pptx_parser
from ai_oversight.reporting import csv_writer, html_report_writer, json_writer, markdown_writer

app = typer.Typer(help="Local AI-usage-report extraction CLI.")
finetune_app = typer.Typer(
    help="Optional LoRA fine-tuning workflow: build a training dataset and train an "
    "adapter with it (never run by parse/extract/batch)."
)
app.add_typer(finetune_app, name="finetune")

_PARSERS = {
    ".pdf": pdf_parser.parse,
    ".pptx": pptx_parser.parse,
}

_BACKENDS = {
    "rules": rules.extract,
    "qwen_local": qwen_local.extract,
    "qwen_local_lora": qwen_local_lora.extract,
}


def _print_version_and_exit(show_version: bool) -> None:
    # A --version eager option, not an @app.command(), because Typer collapses
    # a Typer() app with exactly one registered command into that command's own
    # callback (dropping the command name) -- an extra subcommand like "parse"
    # would silently change this app's top-level invocation shape.
    if show_version:
        typer.echo(ai_oversight.__version__)
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        False,
        "--version",
        callback=_print_version_and_exit,
        is_eager=True,
        help="Show the installed package version and exit.",
    ),
) -> None:
    pass


def _parse_document(document: Path):
    parser = _PARSERS.get(document.suffix.lower())
    if parser is None:
        supported = ", ".join(sorted(_PARSERS))
        typer.echo(f"unsupported file type {document.suffix!r}; supported: {supported}")
        raise typer.Exit(code=1)

    try:
        return parser(document)
    except Exception as exc:  # pragma: no cover - exact exception type is parser-dependent
        typer.echo(f"failed to parse {document}: {exc}", err=True)
        raise typer.Exit(code=1) from exc


def _try_parse_document(document: Path):
    """Like `_parse_document`, but for a batch of files: a single bad file
    (missing, unsupported type, unparseable) is reported and skipped rather
    than aborting every other file in the batch."""
    parser = _PARSERS.get(document.suffix.lower())
    if parser is None:
        supported = ", ".join(sorted(_PARSERS))
        typer.echo(f"skipping {document}: unsupported file type {document.suffix!r}; supported: {supported}", err=True)
        return None
    try:
        return parser(document)
    except Exception as exc:  # noqa: BLE001 - one bad file must not abort the whole batch
        typer.echo(f"skipping {document}: failed to parse ({exc})", err=True)
        return None


@app.command()
def parse(
    document: Path = typer.Argument(..., exists=True, help="PDF or PPTX report to parse."),
    out: Path = typer.Option(..., "--out", help="Where to write the parsed IR JSON."),
) -> None:
    """Parse a report into the intermediate representation (IR). No model is used."""
    parsed = _parse_document(document)

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(parsed.model_dump_json(indent=2))
    typer.echo(f"wrote {out} ({len(parsed.elements)} elements, {len(parsed.warnings)} warnings)")


@app.command()
def vision(
    document: Path = typer.Argument(..., exists=True, help="PDF or PPTX report to run the vision pass on."),
    out: Path = typer.Option(..., "--out", help="Where to write the raw vision observations JSON."),
) -> None:
    """Run only the Granite Vision pass and save its raw observations (no
    text backend). Pairs with `extract --vision-cache`: the slow model load
    + inference happens once here, and iterating on how that output maps to
    fields can re-run the fast text backend alone, as many times as needed,
    against the same saved observations.
    """
    parsed = _parse_document(document)
    try:
        vision_fn = granite_vision.build_default_vision_fn(None)
        observations = granite_vision.run_vision_pass(document, parsed, vision_fn)
    except Exception as exc:
        detail = str(exc)
        message = f"{type(exc).__name__}: {detail}" if detail else type(exc).__name__
        typer.echo(f"vision pass failed: {message}", err=True)
        raise typer.Exit(code=1) from exc

    out.parent.mkdir(parents=True, exist_ok=True)
    granite_vision.save_observations(observations, out)
    typer.echo(f"wrote {out} ({len(observations)} observation(s))")


@app.command()
def extract(
    document: Path = typer.Argument(..., exists=True, help="PDF or PPTX report to extract from."),
    backend: str = typer.Option("rules", "--backend", help="rules (default, no model) or qwen_local."),
    vision: bool = typer.Option(
        None,  # sentinel: resolved to AI_OVERSIGHT_VISION_ENABLED below if --vision isn't passed
        "--vision",
        help="Also recover chart/table data Phase 1 could only flag, via Granite Vision. "
        "Defaults to the AI_OVERSIGHT_VISION_ENABLED env var.",
    ),
    vision_cache: Path = typer.Option(
        None,
        "--vision-cache",
        help="Reuse vision observations saved by the `vision` command instead of "
        "re-running the model. Implies --vision.",
    ),
    out: Path = typer.Option(..., "--out", help="Where to write the extraction result JSON."),
) -> None:
    """Extract the 22 canonical fields, writing <out> and a <out>.review.md summary."""
    if vision_cache is not None:
        vision = True
    elif vision is None:
        vision = Settings.from_env().vision_enabled

    backend_fn = _BACKENDS.get(backend)
    if backend_fn is None:
        supported = ", ".join(sorted(_BACKENDS))
        typer.echo(f"unsupported backend {backend!r}; supported: {supported}", err=True)
        raise typer.Exit(code=1)

    parsed = _parse_document(document)

    vision_observations = []
    vision_warning = None
    backend_input = parsed
    if vision_cache is not None:
        vision_observations = granite_vision.load_observations(vision_cache)
        backend_input = granite_vision.enrich_document_from_observations(parsed, vision_observations)
    elif vision:
        backend_input, vision_observations, vision_warning = granite_vision.enrich_document(document, parsed)

    try:
        result = backend_fn(backend_input)
    except Exception as exc:
        # str(exc) is empty for an argumentless exception (e.g. a bare
        # `raise AttributeError`) -- always include the type so the message
        # is never just "extraction failed: "
        detail = str(exc)
        message = f"{type(exc).__name__}: {detail}" if detail else type(exc).__name__
        typer.echo(f"extraction failed: {message}", err=True)
        raise typer.Exit(code=1) from exc

    if vision:
        result.vision_observations = vision_observations
        for observation in vision_observations:
            if observation.status != "ok":
                result.extraction_warnings.append(
                    f"page/slide {observation.page_or_slide}: vision {observation.task} "
                    f"needs_review: {observation.note}"
                )
        if vision_warning:
            result.extraction_warnings.append(vision_warning)

    out.parent.mkdir(parents=True, exist_ok=True)
    json_writer.write(result, out)
    review_path = out.with_suffix(".review.md")
    markdown_writer.write(result, review_path)
    typer.echo(f"wrote {out} and {review_path}")


@app.command()
def batch(
    documents: list[Path] = typer.Argument(..., help="PDF/PPTX reports to extract from."),
    backend: str = typer.Option("rules", "--backend", help="rules (default, no model) or qwen_local."),
    vision: bool = typer.Option(
        None,
        "--vision",
        help="Also recover chart/table data Phase 1 could only flag, via Granite Vision. "
        "Defaults to the AI_OVERSIGHT_VISION_ENABLED env var.",
    ),
    out: Path = typer.Option(
        ..., "--out", help="Where to write the combined report. A .html path writes an HTML report; any other extension writes CSV."
    ),
) -> None:
    """Extract the 22 canonical fields from each of several documents and
    write one combined report: one row per (file, field), with that field's
    status, value, and confidence. Written as CSV, or as an HTML report if
    --out ends in .html. A file that fails to parse or extract is reported
    and skipped rather than aborting the whole batch."""
    resolved_vision = Settings.from_env().vision_enabled if vision is None else vision

    backend_fn = _BACKENDS.get(backend)
    if backend_fn is None:
        supported = ", ".join(sorted(_BACKENDS))
        typer.echo(f"unsupported backend {backend!r}; supported: {supported}", err=True)
        raise typer.Exit(code=1)

    results = []
    for document in documents:
        parsed = _try_parse_document(document)
        if parsed is None:
            continue

        backend_input = parsed
        vision_observations = []
        vision_warning = None
        if resolved_vision:
            backend_input, vision_observations, vision_warning = granite_vision.enrich_document(
                document, parsed
            )
            if vision_warning:
                typer.echo(f"{document}: {vision_warning}", err=True)

        try:
            result = backend_fn(backend_input)
        except Exception as exc:  # noqa: BLE001 - one bad file must not abort the whole batch
            detail = str(exc)
            message = f"{type(exc).__name__}: {detail}" if detail else type(exc).__name__
            typer.echo(f"skipping {document}: extraction failed ({message})", err=True)
            continue

        if resolved_vision:
            result.vision_observations = vision_observations
            if vision_warning:
                result.extraction_warnings.append(vision_warning)
        results.append(result)

    if not results:
        typer.echo("no file extracted successfully; nothing written", err=True)
        raise typer.Exit(code=1)

    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix.lower() == ".html":
        html_report_writer.write(results, out)
    else:
        csv_writer.write(results, out)
    typer.echo(f"wrote {out} ({len(results)} file(s), {len(results) * 22} row(s))")


@app.command()
def evaluate(
    documents: list[Path] = typer.Argument(..., help="PDF/PPTX reports to evaluate."),
    ground_truth: Path = typer.Option(
        ...,
        "--ground-truth",
        exists=True,
        help="Hand-verified ground-truth fixture (see tests/fixtures/ground_truth.json).",
    ),
    backend: list[str] = typer.Option(
        ["rules", "qwen_local", "qwen_local_lora"],
        "--backend",
        help="Backend(s) to evaluate. Repeat --backend to compare several.",
    ),
) -> None:
    """Run one or more backends over one or more documents and diff each
    result against the ground-truth fixture, reporting per-field
    matches/mismatches per backend. Read-only analysis: never writes a
    report file, and doesn't touch `batch`'s CSV/HTML output. A document or
    backend combination that fails to parse/extract (e.g. `qwen_local_lora`
    with no adapter trained yet) is reported and skipped rather than
    aborting the whole command."""
    backend = list(dict.fromkeys(backend))  # a repeated --backend must not double-count
    ground_truth_by_file = load_ground_truth(ground_truth)
    requested_backends = [name for name in backend if name in _BACKENDS]
    for name in backend:
        if name not in _BACKENDS:
            supported = ", ".join(sorted(_BACKENDS))
            typer.echo(f"skipping unsupported backend {name!r}; supported: {supported}", err=True)

    if not requested_backends:
        supported = ", ".join(sorted(_BACKENDS))
        typer.echo(f"no valid --backend given (supported: {supported}); nothing to evaluate", err=True)
        raise typer.Exit(code=1)

    results_by_backend: dict[str, list[FieldComparison]] = {name: [] for name in requested_backends}
    parsed_documents: set[str] = set()
    for document in documents:
        parsed = _try_parse_document(document)
        if parsed is None:
            continue
        parsed_documents.add(document.name)
        document_ground_truth = ground_truth_by_file.get(document.name, {})

        for backend_name in requested_backends:
            backend_fn = _BACKENDS[backend_name]
            try:
                result = backend_fn(parsed)
            except Exception as exc:  # noqa: BLE001 - one bad document/backend must not abort the rest
                detail = str(exc)
                message = f"{type(exc).__name__}: {detail}" if detail else type(exc).__name__
                typer.echo(f"skipping {document} for backend {backend_name!r}: {message}", err=True)
                continue
            results_by_backend[backend_name].extend(
                compare_to_ground_truth(result, document_ground_truth)
            )

    typer.echo(format_report(results_by_backend, len(parsed_documents)))


@finetune_app.command("build-dataset")
def build_dataset(
    documents: list[Path] = typer.Argument(..., help="PDF/PPTX reports to build training examples from."),
    ground_truth: Path = typer.Option(
        ...,
        "--ground-truth",
        exists=True,
        help="Hand-verified ground-truth fixture (see tests/fixtures/ground_truth.json).",
    ),
    out: Path = typer.Option(..., "--out", help="Where to write the training examples (JSONL)."),
) -> None:
    """Build a LoRA fine-tuning dataset: one prompt/completion example per
    chunk `qwen_local` would see at inference time, labeled from hand-
    verified ground truth. Writes <out> (train.jsonl) and a sibling
    valid.jsonl (mlx-lm requires both). This is a separate, opt-in
    data-prep step -- it is never run as part of `parse`, `extract`, or
    `batch`. A document with no ground-truth entries at all is reported and
    skipped, rather than silently producing all-empty completions that
    would teach the model to abstain on a document that might have real
    field values."""
    ground_truth_by_file = load_ground_truth(ground_truth)

    examples = []
    any_document_used = False
    for document in documents:
        parsed = _parse_document(document)
        if document.name not in ground_truth_by_file:
            typer.echo(
                f"skipping {document}: no ground-truth entries for {document.name!r} in {ground_truth} "
                "(would otherwise produce all-empty completions for every chunk)",
                err=True,
            )
            continue
        any_document_used = True
        document_ground_truth = ground_truth_by_file[document.name]
        examples.extend(build_examples(parsed, document_ground_truth))

    if not any_document_used:
        typer.echo("no document had ground-truth entries; nothing written", err=True)
        raise typer.Exit(code=1)

    # mlx-lm's LoRA trainer requires a valid.jsonl file alongside train.jsonl
    # in the same directory -- split off the last ~20% of examples (but
    # always at least one for each file; a single-example dataset is used
    # for both so neither file is ever left empty) as that validation set.
    if len(examples) <= 1:
        train_examples, valid_examples = examples, examples
    else:
        split_at = max(1, len(examples) - max(1, len(examples) // 5))
        train_examples, valid_examples = examples[:split_at], examples[split_at:]

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for example in train_examples:
            f.write(json.dumps(example) + "\n")
    valid_out = out.parent / "valid.jsonl"
    with valid_out.open("w") as f:
        for example in valid_examples:
            f.write(json.dumps(example) + "\n")
    typer.echo(f"wrote {out} ({len(train_examples)} example(s)) and {valid_out} ({len(valid_examples)} example(s))")


@finetune_app.command("train")
def train(
    dataset: Path = typer.Argument(
        ..., exists=True, help="JSONL training examples (train.jsonl) from `finetune build-dataset`."
    ),
    run_name: str = typer.Option(
        "default", "--run-name", help="Name for this run's adapter output subdirectory."
    ),
    iters: int = typer.Option(
        DEFAULT_ITERS,
        "--iters",
        help="Training iterations. The small default suits the tiny datasets "
        "`finetune build-dataset` typically produces; raise it for a bigger dataset.",
    ),
) -> None:
    """Fine-tune `lora_base_model` (a separate, LoRA-fine-tunable MLX build
    used only by the `qwen_local_lora` backend -- never `qwen_local`'s own
    model) with LoRA against <dataset>, via mlx-lm (requires the 'lora'
    extra, Apple Silicon only -- see `uv sync --extra lora`). Writes the
    resulting adapter under <cache_dir>/lora_adapters/<run-name>."""
    try:
        adapter_path = run_training(dataset, run_name=run_name, iters=iters)
    except Exception as exc:  # mirrors `extract`'s broad-exception handling
        # str(exc) is empty for an argumentless exception -- always include
        # the type so the message is never just "training failed: "
        detail = str(exc)
        message = f"{type(exc).__name__}: {detail}" if detail else type(exc).__name__
        typer.echo(f"training failed: {message}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(f"wrote adapter to {adapter_path}")
