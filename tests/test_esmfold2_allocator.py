"""The ESMFold2 adapter must give CUDA a fragmentation-safe allocator before init."""
import os
from pathlib import Path

from src.science.scoring import esmfold2_runner

ENV = "PYTORCH_CUDA_ALLOC_CONF"


def test_unset_allocator_defaults_to_expandable_segments(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    recorded = esmfold2_runner.configure_cuda_allocator()
    assert os.environ[ENV] == "expandable_segments:True"
    assert recorded == {"source": "adapter_default", "value": "expandable_segments:True"}


def test_explicit_executor_allocator_is_never_overridden(monkeypatch):
    pinned = "expandable_segments:True,max_split_size_mb:128,garbage_collection_threshold:0.8"
    monkeypatch.setenv(ENV, pinned)
    recorded = esmfold2_runner.configure_cuda_allocator()
    assert os.environ[ENV] == pinned
    assert recorded == {"source": "environment", "value": pinned}


def test_pinned_stock_allocator_stays_pinned(monkeypatch):
    monkeypatch.setenv(ENV, "expandable_segments:False")
    esmfold2_runner.configure_cuda_allocator()
    assert os.environ[ENV] == "expandable_segments:False"


def test_blank_allocator_setting_counts_as_unset(monkeypatch):
    monkeypatch.setenv(ENV, "  ")
    recorded = esmfold2_runner.configure_cuda_allocator()
    assert os.environ[ENV] == "expandable_segments:True"
    assert recorded["source"] == "adapter_default"


def test_allocator_is_configured_before_torch_initialises_cuda():
    source = Path(esmfold2_runner.__file__).read_text()
    main_source = source.split("def main(spec_path):", 1)[1]
    configured = main_source.index("configure_cuda_allocator()")
    first_cuda_use = min(main_source.index(text) for text in ("import torch", "import numpy", "CUDA_VISIBLE_DEVICES"))
    assert configured < first_cuda_use
    assert '"cuda_allocator": allocator' in source
