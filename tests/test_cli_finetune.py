import json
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
