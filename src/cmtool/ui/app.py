"""The local UI's HTTP layer: a thin shell over :mod:`cmtool.ui.bridge`.

Local only, by design. The server binds to loopback, holds no state a restart
would miss, and fetches nothing from the network -- the page and its scripts come
out of the installed package. It is meant to be started in front of an audience and
to work on a laptop with the wifi off.

The page itself is the same one the public web version serves. There, the bridge
runs inside the browser; here it runs in this process, which is what makes CAD
export possible, since that needs cadquery.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from cmtool.ui import bridge
from cmtool.ui.model import DesignParams


def _static_dir(package: str) -> Path:
    from importlib import resources

    return Path(str(resources.files(package))) / "static"


def create_app() -> Any:
    """Build the FastAPI application.

    Separated from serving so the tests can drive it with ``TestClient`` without
    binding a port.
    """
    try:
        from fastapi import FastAPI, HTTPException
        from fastapi.responses import FileResponse, HTMLResponse, Response
        from fastapi.staticfiles import StaticFiles
    except ModuleNotFoundError as exc:  # pragma: no cover - dependency guard
        raise ModuleNotFoundError(
            "the local UI needs FastAPI and uvicorn: install them with\n"
            "    uv sync --extra ui\n"
            "or  pip install 'cmtool[ui]'"
        ) from exc

    ui_static = _static_dir("cmtool.ui")
    viz_static = _static_dir("cmtool.viz")
    app = FastAPI(title="cmtool", docs_url=None, redoc_url=None)

    @app.get("/", response_class=HTMLResponse)
    def index() -> Any:
        return HTMLResponse((ui_static / "index.html").read_text(encoding="utf-8"))

    # A plain ``def`` endpoint runs on a worker thread, so a solve never blocks the
    # page from loading anything else.
    @app.post("/api/call/{name}")
    def call(name: str, payload: dict[str, Any]) -> Any:
        """Run one page function. A refused design is still a 200: the reply says why."""
        reply = bridge.call(name, json.dumps(payload))
        if name == "meta":
            body = json.loads(reply)
            body["result"]["cad_available"] = _cad_available()
            reply = json.dumps(body)
        return Response(reply, media_type="application/json")

    @app.post("/api/export/{kind}")
    def export(kind: str, payload: dict[str, Any]) -> Any:
        """Build and return an STL, a STEP or a print sheet."""
        if kind not in {"stl", "step", "sheet"}:
            raise HTTPException(status_code=404, detail=f"unknown export {kind!r}")
        if not _cad_available():
            raise HTTPException(
                status_code=503,
                detail="CAD export needs cadquery: uv sync --extra cad",
            )
        try:
            path, media = _build_export(DesignParams.from_dict(payload), kind)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=bridge.explain(exc)) from exc
        return FileResponse(path, media_type=media, filename=path.name)

    app.mount("/static", StaticFiles(directory=str(ui_static)), name="static")
    app.mount("/shared", StaticFiles(directory=str(viz_static)), name="shared")
    return app


def _cad_available() -> bool:
    """Whether cadquery is importable, so the page can grey out what it cannot do."""
    from importlib.util import find_spec

    return find_spec("cadquery") is not None


def _build_export(params: DesignParams, kind: str) -> tuple[Path, str]:
    """Build the requested artefact into a temp directory and return its path."""
    import tempfile
    import warnings

    from cmtool.cad import check_printability, export_solid, write_print_sheet
    from cmtool.cad.mechanism import MechanismCadSpec, build_mechanism
    from cmtool.materials import Material, Printer
    from cmtool.ui.model import _convert

    linkage = params.to_linkage()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mechanism = _convert(params, linkage)
        printer_cfg = Printer.load(params.printer)
        material_cfg = Material.load(params.material)
        spec = MechanismCadSpec(link_width_mm=10.0, pen_hole_diameter_mm=5.0)
        solid, layout = build_mechanism(mechanism, spec=spec, printer=printer_cfg)

    out = Path(tempfile.mkdtemp(prefix="cmtool_ui_"))
    stem = params.name or "design"
    if kind in {"stl", "step"}:
        paths = export_solid(solid, out, stem, formats=(kind,))
        return paths[kind], "application/octet-stream"

    thinnest = min(s.geometry.thickness_mm for s in mechanism.sizing.values())
    check = check_printability(solid, printer_cfg, min_feature_mm=thinnest)
    sheet = write_print_sheet(
        out / f"{stem}_print_sheet.md",
        title=f"compliant mechanism {stem}",
        printer=printer_cfg,
        material=material_cfg,
        purpose="Exported from the cmtool UI.",
        check=check,
        details={
            "input arc (deg)": (
                f"{mechanism.input_range_deg[0]:.2f} to {mechanism.input_range_deg[1]:.2f}"
            ),
            "printed unstressed at (deg)": f"{mechanism.reference_input_deg:.2f}",
            "flexure thickness (mm)": thinnest,
            "flexure lengths (mm)": {
                n: round(s.geometry.length_mm, 2) for n, s in mechanism.sizing.items()
            },
            "binding joint": mechanism.feasibility.binding_joint,
            "max utilisation": round(mechanism.feasibility.max_utilisation, 3),
            "PRBM model per joint": mechanism.feasibility.prbm_models,
            "pen hole at coupler point (mm)": (
                f"5.0 dia at ({layout.coupler_pad_mm[0]:.1f}, {layout.coupler_pad_mm[1]:.1f})"
                if layout.coupler_pad_mm
                else "none"
            ),
        },
        instructions=[
            "Print flat on the bed, mechanism plane parallel to it, so the flexures bend in-plane.",
            "No supports. OrcaSlicer, 0.2 mm layers, Arachne wall generator.",
            "Check every flexure under a bright light before flexing anything.",
        ],
    )
    return sheet, "text/markdown"
