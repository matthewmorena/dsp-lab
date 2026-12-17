from importlib.metadata import version

import dsp_lab


def test_package_import():
    assert dsp_lab.__name__ == "dsp_lab"


def test_package_metadata():
    assert version("dsp-lab")
