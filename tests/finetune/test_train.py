import sys
from pathlib import Path

import pytest

from ai_oversight.config import Settings
from ai_oversight.extractors._local_llm_shared import ModelNotAvailableError
from ai_oversight.finetune import train
from ai_oversight.finetune.train import run_training


def test_run_training_raises_friendly_error_when_lora_extra_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "mlx_lm", None)

    with pytest.raises(ModelNotAvailableError, match="lora"):
        run_training(Path("train.jsonl"))


def test_run_training_calls_train_fn_with_base_model_and_dataset_and_returns_adapter_path(tmp_path):
    recorded = {}

    def fake_train_fn(**kwargs):
        recorded.update(kwargs)

    dataset_path = tmp_path / "train.jsonl"
    dataset_path.write_text('{"prompt": "p", "completion": "{}"}\n')
    (tmp_path / "valid.jsonl").write_text('{"prompt": "p", "completion": "{}"}\n')

    settings = Settings(cache_dir=tmp_path)
    adapter_path = run_training(dataset_path, settings=settings, run_name="t1", train_fn=fake_train_fn)

    assert adapter_path == tmp_path / "lora_adapters" / "t1"
    assert recorded["base_model"] == settings.lora_base_model
    assert recorded["dataset_path"] == dataset_path
    assert recorded["adapter_path"] == adapter_path


def test_run_training_uses_default_iters_unless_overridden(tmp_path):
    recorded = {}

    def fake_train_fn(**kwargs):
        recorded.update(kwargs)

    dataset_path = tmp_path / "train.jsonl"
    dataset_path.write_text('{"prompt": "p", "completion": "{}"}\n')
    (tmp_path / "valid.jsonl").write_text('{"prompt": "p", "completion": "{}"}\n')
    settings = Settings(cache_dir=tmp_path)

    run_training(dataset_path, settings=settings, train_fn=fake_train_fn)
    assert recorded["iters"] == train.DEFAULT_ITERS

    run_training(dataset_path, settings=settings, train_fn=fake_train_fn, iters=5)
    assert recorded["iters"] == 5


def test_run_training_raises_friendly_error_when_dataset_does_not_exist(tmp_path):
    with pytest.raises(ModelNotAvailableError, match="does not exist"):
        run_training(tmp_path / "missing.jsonl", settings=Settings(cache_dir=tmp_path), train_fn=lambda **kw: None)


def test_run_training_raises_friendly_error_when_valid_jsonl_is_missing(tmp_path):
    dataset_path = tmp_path / "train.jsonl"
    dataset_path.write_text('{"prompt": "p", "completion": "{}"}\n')
    # no sibling valid.jsonl written

    with pytest.raises(ModelNotAvailableError, match="valid.jsonl"):
        run_training(dataset_path, settings=Settings(cache_dir=tmp_path), train_fn=lambda **kw: None)
