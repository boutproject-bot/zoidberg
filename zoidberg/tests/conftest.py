import pytest

from .. import unstructured_common


@pytest.fixture(autouse=True)
def _no_progress_bars(monkeypatch):
    """No progress bars in the test output, whenever tqdm was imported (tests
    that look at bars replace ``tqdm`` themselves)."""
    monkeypatch.setattr(unstructured_common, "tqdm", None)
