# Compliant linkage toolkit

Turns a planar four-bar linkage into a flexure (compliant) mechanism, tells you whether it can
be built and which joint limits it, and predicts how it moves and how hard it is to turn. Two
models run side by side, a pseudo-rigid-body model and a nonlinear beam model, so you can see
where the simple one is good enough.

**[Try it in your browser](https://meghraval30.github.io/compliant-linkage-toolkit/)**, nothing
to install. Drag a joint and the design is solved again on the spot.

[![A flexure four-bar moving through its swing, with its verdict and controls](docs/figures/app.gif)](https://meghraval30.github.io/compliant-linkage-toolkit/)

> **These are predictions. No part has been printed or measured yet.** The material constants
> and the thinnest printable flexure are placeholders, every result that uses one is marked, and
> the page lets you type your own values.

## What it cannot do

- Planar four-bars only, with one straight flexure of constant thickness at each joint.
- "Can be built" checks two things: bending strain, and whether each flexure fits on its links.
  Not fatigue, creep, sharp corners, sideways buckling, or links hitting each other.
- Linear elastic, uniform material. No output load, gravity, friction or inertia.
- No measurement yet, so nothing here says how far a printed part departs from the models.

## Checked against published work

[docs/validation.md](docs/validation.md) recreates cases from three papers by O. Sorgonà and
co-authors, and classical cantilever results, and reports the difference each time, including
where the comparison does not work out. The authors have not reviewed or
endorsed it, apart from confirming two misprints in one table.

## Run it on your computer

You need [uv](https://docs.astral.sh/uv/getting-started/installation/), which also fetches the
right Python.

```bash
git clone https://github.com/MeghRaval30/compliant-linkage-toolkit
cd compliant-linkage-toolkit
uv sync --extra ui --extra cad
uv run cmtool ui
```

This is the same page as the web version, plus STL and STEP export for printing. From Python:

```python
from cmtool import Linkage, convert, fit_input_arc, simulate

mech = Linkage.from_json("examples/designs/fb_02_0052.json")
arc = fit_input_arc(mech, max_joint_excursion_deg=22.0)  # flexures cannot rotate far
cm = convert(mech, material="PLA", printer="kobra2_neo", input_range_deg=arc.input_range_deg)

cm.feasibility.feasible  # can this be built out of flexures?
cm.feasibility.binding_joint  # which joint limits it

prbm = simulate(cm, solver="prbm", n_steps=61)
beam = simulate(cm, solver="beam_fea", n_steps=61)
beam.input_torque_nmm  # torque to hold each input angle
```

`uv run cmtool --help` lists the command-line tools: design search, CAD export, print sheets,
test coupons, figures, and camera tracking for the measurements still to come.

## The rule behind the verdict

Strain wants a long flexure and the link it sits on only has room for a short one. Eliminating
the length gives the largest rotation a joint can take each way:

```
θ_max = 2 · f · l · ε_allow / (t · SF)
```

with `l` the shorter neighbouring link, `f = 0.8` the share of it a flexure may use, `t` the
flexure thickness and `SF` a safety factor. The limit is set by **the length of the neighbouring
link**, so a crank-rocker with a short crank is the wrong shape for flexures.

## Documentation

| | |
|---|---|
| [walkthrough.md](docs/walkthrough.md) | what each part does, in plain language |
| [physics.md](docs/physics.md) | models, conventions and where each stops being valid |
| [validation.md](docs/validation.md) | comparison with published cases |
| [conversion_artefact.md](docs/results/conversion_artefact.md) | why flexures must be placed by their middle |
| [status.md](docs/status.md) | what is done, what has to be printed and measured next |
| [development.md](docs/development.md) | tests, code layout, how the web page is built |
| [extending.md](docs/extending.md) | adding linkages, flexures, solvers and design methods |

## Citing

Use [CITATION.cff](CITATION.cff), or GitHub's "Cite this repository" button:

> M. Raval and contributors, *compliant-linkage-toolkit (cmtool)*, version 0.1.0.dev0, Pandit
> Deendayal Energy University, 2026. https://github.com/MeghRaval30/compliant-linkage-toolkit

If you use one of the recreated cases, please cite the original paper too; the references are in
[docs/validation.md](docs/validation.md).

Code: [MIT](LICENSE). Data: [CC BY 4.0](LICENSE-DATA). The page uses the
[Barlow](src/cmtool/ui/static/fonts/OFL.txt) typeface under the SIL Open Font License.
