import json
import sys
from pathlib import Path

from typer.testing import CliRunner

from ai_oversight.cli import app

runner = CliRunner()

SAMPLE_PDF = Path(__file__).parent.parent / "data" / "samples" / "Sample_Internal_AI_Oversight_Report.pdf"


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


def test_finetune_train_reports_friendly_error_without_lora_extra(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "mlx_lm", None)
    dataset = tmp_path / "train.jsonl"
    dataset.write_text('{"prompt": "p", "completion": "{}"}\n')

    result = runner.invoke(app, ["finetune", "train", str(dataset)])

    assert result.exit_code == 1
    # result.output (not result.stdout): the CLI follows `extract`'s existing
    # pattern of printing this friendly message to stderr (see
    # test_extract_qwen_local_without_llm_extra_gives_a_friendly_error in
    # tests/test_cli_extract.py), and under the installed click's Result
    # (8.2+), .stdout no longer includes stderr the way .output does.
    assert "lora" in result.output.lower()


NOT_IN_GROUND_TRUTH_PDF = Path(__file__).parent.parent / "data" / "samples" / "Vision_Required_Internal_AI_Risk_Report.pdf"


def test_finetune_build_dataset_warns_and_skips_a_document_with_no_ground_truth_entries(tmp_path):
    out = tmp_path / "train.jsonl"

    result = runner.invoke(app, [
        "finetune", "build-dataset",
        str(SAMPLE_PDF), str(NOT_IN_GROUND_TRUTH_PDF),
        "--ground-truth", str(Path(__file__).parent / "fixtures" / "ground_truth.json"),
        "--out", str(out),
    ])

    assert result.exit_code == 0, result.output
    assert "skipping" in result.output
    assert NOT_IN_GROUND_TRUTH_PDF.name in result.output
    # the skipped document must not contribute any all-empty completions
    lines = out.read_text().strip().splitlines()
    assert len(lines) > 0


def test_finetune_build_dataset_exits_1_when_no_document_has_ground_truth(tmp_path):
    out = tmp_path / "train.jsonl"

    result = runner.invoke(app, [
        "finetune", "build-dataset",
        str(NOT_IN_GROUND_TRUTH_PDF),
        "--ground-truth", str(Path(__file__).parent / "fixtures" / "ground_truth.json"),
        "--out", str(out),
    ])

    assert result.exit_code == 1
    assert "nothing written" in result.output
    assert not out.exists()


def test_finetune_build_dataset_also_writes_a_sibling_valid_jsonl(tmp_path):
    out = tmp_path / "train.jsonl"

    result = runner.invoke(app, [
        "finetune", "build-dataset",
        str(SAMPLE_PDF),
        "--ground-truth", str(Path(__file__).parent / "fixtures" / "ground_truth.json"),
        "--out", str(out),
    ])

    assert result.exit_code == 0, result.output
    valid_out = tmp_path / "valid.jsonl"
    assert valid_out.exists()
    valid_lines = valid_out.read_text().strip().splitlines()
    assert len(valid_lines) > 0
    json.loads(valid_lines[0])  # each line is a standalone JSON example


def test_finetune_train_catches_broad_exception_not_just_model_not_available(tmp_path, monkeypatch):
    # mirrors tests/test_cli_extract.py's
    # test_extract_failure_message_is_never_blank_even_for_an_argumentless_exception
    # -- a malformed-dataset ValueError from the real (not-installed-here)
    # mlx_lm call must be caught the same friendly way as a missing extra.
    from ai_oversight import cli

    def broken_run_training(*args, **kwargs):
        raise ValueError("malformed dataset")

    monkeypatch.setattr(cli, "run_training", broken_run_training)
    dataset = tmp_path / "train.jsonl"
    dataset.write_text('{"prompt": "p", "completion": "{}"}\n')

    result = runner.invoke(app, ["finetune", "train", str(dataset)])

    assert result.exit_code == 1
    assert "ValueError" in result.output
    assert "malformed dataset" in result.output


def test_finetune_train_iters_option_is_passed_through_to_run_training(tmp_path, monkeypatch):
    from ai_oversight import cli

    recorded = {}

    def fake_run_training(dataset, *, run_name="default", iters=None):
        recorded["iters"] = iters
        return tmp_path / "lora_adapters" / run_name

    monkeypatch.setattr(cli, "run_training", fake_run_training)
    dataset = tmp_path / "train.jsonl"
    dataset.write_text('{"prompt": "p", "completion": "{}"}\n')

    result = runner.invoke(app, ["finetune", "train", str(dataset), "--iters", "7"])

    assert result.exit_code == 0, result.output
    assert recorded["iters"] == 7


def test_finetune_train_rejects_a_nonexistent_dataset_path_without_a_raw_traceback():
    result = runner.invoke(app, ["finetune", "train", "/no/such/train.jsonl"])

    assert result.exit_code != 0
    assert "Traceback" not in result.output
