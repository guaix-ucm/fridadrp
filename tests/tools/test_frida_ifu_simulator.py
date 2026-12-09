import sys

import astropy.units as u
import pytest
from fridadrp.tools.frida_ifu_simulator import main

def test_main():
    with pytest.raises(SystemExit):
        main(['--version'])


def run_main(monkeypatch, args):
    """Run main() with the given command-line arguments.

    sys.argv is also set, since main() stops when it contains only the
    program name (as happens when pytest is executed without arguments).
    """
    monkeypatch.setattr(sys, "argv", ["fridadrp-ifu_simulator"] + args)
    main(args)


@pytest.mark.parametrize("gain", ["0", "-1"])
def test_invalid_gain(monkeypatch, gain):
    """A non-positive gain is rejected before starting the simulation"""
    args = ["--scene", "scene.yaml", "--grating", "MEDIUM-K", "--scale", "COARSE", "--gain", gain]
    with pytest.raises(ValueError, match="Invalid gain"):
        run_main(monkeypatch, args)


@pytest.mark.parametrize("extra_args, gain_expected", [([], 1.0), (["--gain", "2.5"], 2.5)])
def test_gain_passed_to_ifu_simulator(monkeypatch, tmp_path, extra_args, gain_expected):
    """The gain (electron/ADU, default 1) is passed to the numina IFU simulator"""
    captured = {}

    def fake_ifu_simulator(**kwargs):
        captured.update(kwargs)

    # avoid running the simulation and downloading the auxiliary files
    monkeypatch.setattr("fridadrp.tools.frida_ifu_simulator.ifu_simulator", fake_ifu_simulator)
    monkeypatch.setattr("fridadrp.tools.frida_ifu_simulator.define_auxiliary_files", lambda grating, logger=None: {})
    args = ["--scene", "scene.yaml", "--grating", "MEDIUM-K", "--scale", "COARSE", "--output_dir", str(tmp_path)]
    run_main(monkeypatch, args + extra_args)
    assert captured["gain"] == gain_expected * u.electron / u.adu


@pytest.mark.parametrize("extra_args, expected_ifu_3D", [([], "no"), (["--expected_ifu_3D", "only"], "only")])
def test_expected_ifu_3D_passed_to_ifu_simulator(monkeypatch, tmp_path, extra_args, expected_ifu_3D):
    """The computation of the expected (noise-free) data cube is passed to the numina IFU simulator"""
    captured = {}

    def fake_ifu_simulator(**kwargs):
        captured.update(kwargs)

    # avoid running the simulation and downloading the auxiliary files
    monkeypatch.setattr("fridadrp.tools.frida_ifu_simulator.ifu_simulator", fake_ifu_simulator)
    monkeypatch.setattr("fridadrp.tools.frida_ifu_simulator.define_auxiliary_files", lambda grating, logger=None: {})
    args = ["--scene", "scene.yaml", "--grating", "MEDIUM-K", "--scale", "COARSE", "--output_dir", str(tmp_path)]
    run_main(monkeypatch, args + extra_args)
    assert captured["expected_ifu_3D"] == expected_ifu_3D


def test_invalid_expected_ifu_3D(monkeypatch):
    """Values other than no, yes and only are rejected by the argument parser"""
    args = ["--scene", "scene.yaml", "--grating", "MEDIUM-K", "--scale", "COARSE", "--expected_ifu_3D", "maybe"]
    with pytest.raises(SystemExit):
        run_main(monkeypatch, args)
