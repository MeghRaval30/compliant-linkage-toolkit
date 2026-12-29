"""A missing optional package has to name its extra, not print a traceback."""

from __future__ import annotations

import pytest

from cmtool import cli


@pytest.mark.parametrize(("module", "extra"), [("cv2", "vision"), ("matplotlib.pyplot", "plot")])
def test_the_missing_extra_is_named(monkeypatch, capsys, module, extra):
    def fail() -> None:
        raise ModuleNotFoundError(f"No module named {module!r}", name=module)

    monkeypatch.setattr(cli, "app", fail)
    with pytest.raises(SystemExit) as stop:
        cli.main()
    assert stop.value.code == 2
    assert f"--extra {extra}" in capsys.readouterr().out


def test_other_import_errors_are_not_hidden(monkeypatch):
    def fail() -> None:
        raise ModuleNotFoundError("No module named 'cmtool.oops'", name="cmtool.oops")

    monkeypatch.setattr(cli, "app", fail)
    with pytest.raises(ModuleNotFoundError):
        cli.main()
