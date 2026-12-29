"""An installed copy has no repository around it, and the browser has even less."""

from __future__ import annotations

import subprocess
import sys
import textwrap
import zipfile
from pathlib import Path

import pytest

from cmtool.core import config
from cmtool.core.provenance import git_commit


def test_configs_are_found_inside_the_package_when_there_is_no_repository(tmp_path):
    """`pip install` used to leave every command failing with 'no configs directory'."""
    pytest.importorskip("yaml")
    archive = _app_zip(tmp_path)
    with zipfile.ZipFile(archive) as z:
        z.extractall(tmp_path / "app")
    code = textwrap.dedent(
        """
        import json, sys
        sys.path.insert(0, sys.argv[1])
        for blocked in ("scipy", "typer", "rich", "pydantic", "matplotlib", "cadquery", "fastapi"):
            sys.modules[blocked] = None
        import cmtool
        from cmtool.ui.bridge import call
        assert cmtool.__file__.startswith(sys.argv[1]), cmtool.__file__
        params = json.loads(call("preset", '{"name": "demo_pair"}'))["result"]
        reply = json.loads(call("solve", json.dumps(params)))
        assert reply["ok"], reply
        print(reply["result"]["comparison"]["fea"]["peak_torque_nmm"])
        """
    )
    done = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path / "app")],
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )
    assert done.returncode == 0, done.stderr
    assert float(done.stdout) == pytest.approx(30.4, abs=0.2)


def _app_zip(folder: Path) -> Path:
    sys.path.insert(0, "tools")
    try:
        from build_site import app_zip
    finally:
        sys.path.pop(0)
    path = folder / "app.zip"
    path.write_bytes(app_zip())
    return path


def test_the_wheel_is_told_to_carry_configs_and_designs():
    text = Path("pyproject.toml").read_text(encoding="utf-8")
    assert '"configs" = "cmtool/_data/configs"' in text
    assert '"examples/designs" = "cmtool/_data/designs"' in text


def test_a_build_without_git_reports_its_stamped_commit(monkeypatch):
    monkeypatch.setenv("CMTOOL_COMMIT", "abc123")
    assert git_commit() == "abc123"


def test_a_loaded_config_is_a_copy(tmp_path):
    """Parsing is cached, so handing out the cached object would let edits leak."""
    path = tmp_path / "x.yaml"
    path.write_text("a: {b: 1}\n", encoding="utf-8")
    config.load_yaml(path)["a"]["b"] = 99
    assert config.load_yaml(path)["a"]["b"] == 1
