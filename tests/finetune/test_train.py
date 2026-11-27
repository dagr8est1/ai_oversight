import sys
from pathlib import Path

import pytest

from ai_oversight.config import Settings
from ai_oversight.extractors._local_llm_shared import ModelNotAvailableError
from ai_oversight.finetune.train import run_training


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
