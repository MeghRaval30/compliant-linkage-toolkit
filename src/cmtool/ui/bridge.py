"""The page's whole vocabulary: a name and a JSON payload in, a JSON reply out.

Two things call this. ``cmtool ui`` puts it behind HTTP on this machine, and the
public web page runs it inside the browser, in Pyodide. Because both go through
:func:`call`, the page has one implementation of everything, and the numbers a
visitor sees come from the same Python the tests check.

Replies are ``{"ok": true, "result": ...}`` or ``{"ok": false, "error": "..."}``,
where the error is a sentence the person at the page can act on.
"""

from __future__ import annotations

import json
import warnings
from collections import OrderedDict
from collections.abc import Callable
from typing import Any

from cmtool.convert.arc import ArcFitError
from cmtool.core.config import ConfigError
from cmtool.core.graph import LinkageError
from cmtool.solvers.beam import ConvergenceError
from cmtool.ui.model import (
    PRESETS,
    DesignParams,
    flexure_matrices,
    load_design,
    preset_params,
    results_csv,
    solve,
)

#: How many solved designs to keep. Each is a few hundred kB of scene.
CACHE_SIZE = 24

_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()


def _solved(params: DesignParams) -> dict[str, Any]:
    """Solve, or return the stored answer to an identical question."""
    key = params.cache_key
    if key in _cache:
        _cache.move_to_end(key)
        return _cache[key]
    result = solve(params)
    _cache[key] = result
    while len(_cache) > CACHE_SIZE:
        _cache.popitem(last=False)
    return result


def meta(_: dict[str, Any]) -> dict[str, Any]:
    """Everything the page needs once: examples, defaults, drawing style, version."""
    from cmtool import __version__
    from cmtool.core.provenance import git_commit
    from cmtool.materials import Material, Printer
    from cmtool.viz.palette import SERIES, STATUS, STRAIN_RAMP_DARK, STRAIN_RAMP_LIGHT

    defaults = DesignParams()
    material, printer = Material.load(defaults.material), Printer.load(defaults.printer)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assumed = {
            "youngs_modulus_mpa": material.youngs_modulus_mpa(),
            "allowable_strain": material.allowable_strain(),
            "thickness_mm": printer.min_flexure_thickness_mm(),
            "width_mm": printer.part_thickness_mm(),
        }
    return {
        "version": __version__,
        "commit": git_commit(),
        "presets": [{"id": k, "label": v} for k, v in PRESETS.items()],
        "defaults": defaults.to_dict(),
        "assumed": assumed,
        "style": {
            "series": {
                k: {
                    "label": s.label,
                    "light": s.light,
                    "dark": s.dark,
                    "dash": s.dash,
                    "width": s.width,
                    "marker": s.marker,
                }
                for k, s in SERIES.items()
            },
            "rampLight": list(STRAIN_RAMP_LIGHT),
            "rampDark": list(STRAIN_RAMP_DARK),
            "critical": STATUS["critical"],
            "good": STATUS["good"],
            "warning": STATUS["warning"],
            "minFlexureMm": 1.6,
        },
    }


def _params(payload: dict[str, Any]) -> DesignParams:
    return DesignParams.from_dict(payload)


FUNCTIONS: dict[str, Callable[[dict[str, Any]], Any]] = {
    "meta": meta,
    "preset": lambda p: preset_params(str(p.get("name", ""))).to_dict(),
    "load": lambda p: load_design(p).to_dict(),
    "solve": lambda p: _solved(_params(p)),
    "flexures": lambda p: flexure_matrices(_params(p)),
    "design": lambda p: _params(p).to_linkage().to_dict(),
    "csv": lambda p: results_csv(_solved(_params(p))),
}


def explain(error: Exception) -> str:
    """Turn an exception into a sentence for the person at the page."""
    text = str(error)
    if isinstance(error, KeyError):
        return str(error.args[0]) if error.args else "unknown name"
    if isinstance(error, ArcFitError) or "does not assemble at theta2" in text:
        return (
            "The linkage cannot reach that whole swing: somewhere along it the links are too "
            "short to stay connected. Reduce the input swing or change the input angle."
        )
    if isinstance(error, LinkageError) and "does not assemble" in text:
        return (
            "These links cannot connect at this input angle: the coupler and output are too "
            "short to reach each other. Lengthen one of them or change the input angle."
        )
    if isinstance(error, ConvergenceError):
        return (
            "The beam model did not find an equilibrium over this swing. The flexures are "
            "probably bending too far or snapping through. Reduce the input swing."
        )
    if isinstance(error, (ValueError, ConfigError)):
        return text[:1].upper() + text[1:]
    return f"Something went wrong inside the solver ({type(error).__name__}: {text})."


def call(name: str, payload: str = "{}") -> str:
    """Run one function and always return JSON, never raise."""
    if name not in FUNCTIONS:
        return json.dumps({"ok": False, "error": f"no such function: {name}"})
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = FUNCTIONS[name](json.loads(payload or "{}"))
        return json.dumps({"ok": True, "result": result}, allow_nan=False)
    except Exception as error:
        return json.dumps({"ok": False, "error": explain(error)})
