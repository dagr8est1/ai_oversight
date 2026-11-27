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
