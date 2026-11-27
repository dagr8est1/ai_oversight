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
