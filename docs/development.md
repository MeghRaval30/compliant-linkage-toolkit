# Development

```bash
uv sync --extra dev --extra plot --extra data --extra cad --extra vision --extra ui
uv run pytest                 # everything
uv run pytest -m validation   # only checks against theory and published results
uv run pytest -m "not slow"
uv run ruff check src tests tools && uv run ruff format --check src tests tools
uv run mypy
uv run cmtool validate --markdown docs/validation.md --json src/cmtool/ui/static/validation.json
uv run cmtool figures --out docs/figures
```

Tests compare solvers with analytical results, independent formulations and published cases, not
with stored output of this code.

## Layout

A linkage is a graph: bodies are nodes, joints are edges. Solvers claim a topology by inspecting
it, and flexure types, materials, solvers and design strategies are plug-in registries. Only
`kinematics/fourbar.py` assumes a four-bar. See [extending.md](extending.md).

```
src/cmtool/
  core/        linkage graph, units, registries, provenance, configs
  kinematics/  position solvers
  flexures/    geometry, strain, pseudo-rigid-body models, compliance matrices
  convert/     arc fitting, flexure sizing, feasibility, design search
  solvers/     rigid, prbm, beam_fea, and the exact cantilever references
  validation/  published cases and the models needed to recreate them
  cad/         coupons, mechanisms, print sheets, STEP and STL
  metrics/     torque, path distance, model comparison
  vision/      markers, calibration, tracking, uncertainty
  viz/         the scene both the page and the figures draw from
  ui/          the page, and the functions it calls
```

## The web page

There is one page, in `src/cmtool/ui/static/`. It asks for everything by name through
`cmtool.ui.bridge.call`, which takes and returns JSON:

- `cmtool ui` answers over HTTP from this machine;
- the public page runs the same Python inside the browser with
  [Pyodide](https://pyodide.org), in a worker so that nothing freezes.

No formula is written twice. What JavaScript does is draw, and read link lengths off a joint
while it is dragged.

```bash
uv run python tools/build_site.py --out site
PYTHON=.venv/bin/python node tools/check_site.mjs site   # same numbers as native Python?
python -m http.server --directory site 8000
```

The build fetches Pyodide and numpy once, pinned by SHA-256, and the finished site loads nothing
from anywhere else. One example is solved at build time and shown while Python loads, about 9 MB
compressed. `.github/workflows/pages.yml` publishes it from `main`.

## Two rules the code enforces

**No invented physical data.** Every number in `configs/` carries a status. A `placeholder` has
`value: null` and a `provisional_value` that only lets code run; using one marks the result, and
`CMTOOL_STRICT_DATA=1` turns it into an error. A value typed in by a user is recorded as such and
does not make a result physical either.

**Limited input arcs only.** A flexure cannot rotate continuously, so there is no full-turn
default anywhere.
