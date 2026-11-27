from pathlib import Path

from typer.testing import CliRunner

from ai_oversight.cli import app

runner = CliRunner()

SAMPLE_PDF = Path(__file__).parent.parent / "data" / "samples" / "Sample_Internal_AI_Oversight_Report.pdf"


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


def test_evaluate_warns_and_skips_an_unrecognized_backend_but_still_runs_the_valid_one():
    gt_path = Path(__file__).parent / "fixtures" / "ground_truth.json"

    result = runner.invoke(app, [
        "evaluate", str(SAMPLE_PDF),
        "--ground-truth", str(gt_path),
        "--backend", "made_up",
        "--backend", "rules",
    ])

    # result.output (not result.stdout): the warning is printed to stderr,
    # following extract/batch's existing "unsupported backend" pattern --
    # see test_extract_qwen_local_without_llm_extra_gives_a_friendly_error
    # in tests/test_cli_extract.py for the same .stdout-vs-.output note.
    assert result.exit_code == 0, result.output
    assert "made_up" in result.output
    assert "rules" in result.output
    assert "submission_id" in result.output
    assert "Traceback" not in result.output


def test_evaluate_exits_1_when_every_backend_given_is_unrecognized():
    gt_path = Path(__file__).parent / "fixtures" / "ground_truth.json"

    result = runner.invoke(app, [
        "evaluate", str(SAMPLE_PDF),
        "--ground-truth", str(gt_path),
        "--backend", "made_up",
    ])

    assert result.exit_code == 1
    assert "made_up" in result.output
    assert "Traceback" not in result.output


def test_evaluate_dedupes_a_repeated_backend_so_it_is_not_double_counted():
    gt_path = Path(__file__).parent / "fixtures" / "ground_truth.json"

    result = runner.invoke(app, [
        "evaluate", str(SAMPLE_PDF),
        "--ground-truth", str(gt_path),
        "--backend", "rules",
        "--backend", "rules",
    ])

    assert result.exit_code == 0, result.output
    # the per-document coverage line would read "2/1" (or similar) if the
    # repeated --backend double-counted this one document
    assert "rules: 1/1 documents evaluated" in result.output


def test_evaluate_rejects_a_nonexistent_ground_truth_path_without_a_raw_traceback():
    result = runner.invoke(app, [
        "evaluate", str(SAMPLE_PDF),
        "--ground-truth", "/no/such/ground_truth.json",
        "--backend", "rules",
    ])

    assert result.exit_code != 0
    assert "Traceback" not in result.output
