import importlib.util
from pathlib import Path

import pytest

from visioninspect.data.synthetic import synthetic_manifest


@pytest.fixture(scope="session")
def synth(tmp_path_factory):
    """(archive path, manifest) of the synthetic TSFabrics-shaped dataset."""
    return synthetic_manifest(tmp_path_factory.mktemp("synth") / "synthetic.zip")


def load_script(path: str):
    """Import a command-line script (scripts/...) as a module, to call its functions."""
    spec = importlib.util.spec_from_file_location(Path(path).stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
