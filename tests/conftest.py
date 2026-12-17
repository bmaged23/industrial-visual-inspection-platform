import pytest

from visioninspect.data.synthetic import synthetic_manifest


@pytest.fixture(scope="session")
def synth(tmp_path_factory):
    """(archive path, manifest) of the synthetic TSFabrics-shaped dataset."""
    return synthetic_manifest(tmp_path_factory.mktemp("synth") / "synthetic.zip")
