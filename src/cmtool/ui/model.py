"""What the UI sends, and what it gets back.

The UI is a thin shell over the same API the CLI uses: a set of design
parameters in, a :class:`~cmtool.viz.scene.ViewerScene` out. Keeping that
boundary narrow is what stops the UI becoming a second implementation of the
toolkit -- every number it shows came from ``convert``, ``simulate`` and
``build_scene``, not from anything written here.

Everything in this module is pure: no server, no threads, no I/O beyond reading
configs. That makes the solve path testable without starting anything.
"""

from __future__ import annotations

import math
import re
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from cmtool.convert.base import CompliantMechanism
from cmtool.core.config import bundled_data
from cmtool.core.graph import Linkage
from cmtool.core.provenance import canonical_hash
from cmtool.core.units import cross2, rotation_matrix, wrap_to_pi

#: Example designs, by file name under ``examples/designs``. The first one opens by
#: default. None of them has been printed yet.
PRESETS: dict[str, str] = {
    "demo_pair": "Compact four-bar",
    "fb_02_0052": "Larger four-bar 1",
    "fb_02_0090": "Larger four-bar 2",
    "fb_02_0203": "Larger four-bar 3",
    "short_crank": "Short crank (cannot be built)",
}

#: What a person would call each parameter, for error messages.
LABELS = {
    "ground_mm": "Ground length",
    "input_mm": "Input length",
    "coupler_mm": "Coupler length",
    "output_mm": "Output length",
    "coupler_x_mm": "Tracked point x",
    "coupler_y_mm": "Tracked point y",
    "input_angle_deg": "Input angle",
    "swing_deg": "Input swing",
    "arc_start_deg": "Arc start",
    "arc_end_deg": "Arc end",
    "target_excursion_deg": "Joint rotation target",
    "thickness_mm": "Flexure thickness",
    "flexure_length_mm": "Flexure length",
    "width_mm": "Part depth",
    "youngs_modulus_mpa": "Young's modulus",
    "allowable_strain": "Allowable strain",
    "strain_safety_factor": "Safety factor",
    "n_steps": "Number of steps",
}

#: Parameters that may be left empty, meaning "use the default from the configs".
OPTIONAL = frozenset(
    {
        "swing_deg",
        "arc_start_deg",
        "arc_end_deg",
        "thickness_mm",
        "flexure_length_mm",
        "width_mm",
        "youngs_modulus_mpa",
        "allowable_strain",
    }
)

#: Sizes outside this are a slip of the keyboard, not a mechanism.
MAX_LINK_MM = 2000.0


@dataclass
class DesignParams:
    """Everything the UI can change about a design.

    Deliberately flat and JSON-shaped: it is the thing hashed for the cache, the
    thing saved by "Save design JSON", and the thing a URL could carry.
    """

    ground_mm: float = 40.0
    input_mm: float = 32.0
    coupler_mm: float = 44.0
    output_mm: float = 36.0
    coupler_x_mm: float = 22.0
    coupler_y_mm: float = 38.0
    input_angle_deg: float = 90.0
    #: Which of the two ways the loop closes: C to the left (+1) or right (-1) of B->D.
    branch: int = 1
    #: Total input rotation, half to each side of ``input_angle_deg``. The drawn pose is
    #: then the as-printed, unstressed one. Ignored when an explicit arc is given.
    swing_deg: float | None = None
    arc_start_deg: float | None = None
    arc_end_deg: float | None = None
    #: With neither a swing nor an arc, fit the widest arc with this worst-joint excursion.
    target_excursion_deg: float = 22.0
    flexure_type: str = "small_length_pivot"
    thickness_mm: float | None = None
    #: One length for every flexure. ``None`` sizes each to the shortest that survives.
    flexure_length_mm: float | None = None
    width_mm: float | None = None
    youngs_modulus_mpa: float | None = None
    allowable_strain: float | None = None
    strain_safety_factor: float = 1.5
    material: str = "PLA"
    printer: str = "kobra2_neo"
    placement: str = "pivot_matched"
    unstressed_at: str = "mid_arc"
    n_steps: int = 31
    solvers: list[str] = field(default_factory=lambda: ["rigid", "prbm", "fea"])
    name: str = "ui_design"

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable form."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DesignParams:
        """Build from a possibly-partial dictionary, ignoring unknown keys.

        Unknown keys are dropped rather than raising: a design JSON saved by a
        later version should still open, minus whatever it gained.
        """
        if not isinstance(data, dict):
            raise ValueError("a design has to be a JSON object")
        clean = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        problems = []
        for name, label in LABELS.items():
            if name not in clean:
                continue
            value = clean[name]
            if value is None or value == "":
                if name not in OPTIONAL:
                    problems.append(f"{label} is empty. Type a number.")
                clean[name] = None
                continue
            try:
                number = float(value)
            except (TypeError, ValueError):
                problems.append(f"{label} has to be a number, not {value!r}.")
                continue
            if not math.isfinite(number):
                problems.append(f"{label} has to be a finite number.")
            clean[name] = number
        if problems:
            raise ValueError(" ".join(problems))
        if "n_steps" in clean:
            clean["n_steps"] = round(clean["n_steps"])
        clean["branch"] = -1 if clean.get("branch", 1) in (-1, "-1", -1.0) else 1
        clean["name"] = safe_name(clean.get("name", "design"))
        params = cls(**clean)
        params.validate()
        return params

    @property
    def cache_key(self) -> str:
        """Stable digest of every parameter that changes the answer."""
        return canonical_hash(self.to_dict())

    def validate(self) -> None:
        """Reject a design that cannot be solved, with a message a user can act on."""
        problems: list[str] = []
        for name in ("ground_mm", "input_mm", "coupler_mm", "output_mm"):
            value = getattr(self, name)
            if value <= 0.0:
                problems.append(f"{LABELS[name]} must be more than 0 mm.")
            elif value > MAX_LINK_MM:
                problems.append(f"{LABELS[name]} must be at most {MAX_LINK_MM:g} mm.")
        for name in (
            "thickness_mm",
            "flexure_length_mm",
            "width_mm",
            "youngs_modulus_mpa",
            "allowable_strain",
            "strain_safety_factor",
            "swing_deg",
        ):
            value = getattr(self, name)
            if value is not None and value <= 0.0:
                problems.append(f"{LABELS[name]} must be more than 0.")
        if self.allowable_strain is not None and self.allowable_strain > 0.5:
            problems.append("Allowable strain is a fraction: 1% is 0.01.")
        if self.n_steps < 2:
            problems.append("Number of steps must be at least 2.")
        if self.n_steps > 121:
            problems.append("Number of steps above 121 is too slow to be interactive.")
        if (self.arc_start_deg is None) != (self.arc_end_deg is None):
            problems.append("Give both arc ends or neither.")
        if (
            self.arc_start_deg is not None
            and self.arc_end_deg is not None
            and abs(self.arc_end_deg - self.arc_start_deg) < 1e-6
        ):
            problems.append("The input arc has zero width.")
        unknown = set(self.solvers) - {"rigid", "prbm", "fea"}
        if unknown:
            problems.append(f"unknown solvers {sorted(unknown)}")
        if not self.solvers:
            problems.append("Choose at least one solver.")

        # The four-bar inequality: without it there is no assembly to solve.
        lengths = sorted([self.ground_mm, self.input_mm, self.coupler_mm, self.output_mm])
        if lengths[3] >= lengths[0] + lengths[1] + lengths[2]:
            problems.append(
                f"The longest link ({lengths[3]:g} mm) is longer than the other three "
                f"together ({lengths[0] + lengths[1] + lengths[2]:g} mm), so the loop "
                "cannot close."
            )
        if problems:
            raise ValueError(" ".join(problems))

    def to_linkage(self) -> Linkage:
        """Build the rigid linkage, with its input arc resolved.

        The arc is fitted when the caller did not give one, using the same
        ``fit_input_arc`` the CLI uses -- there is no separate UI notion of a
        reasonable arc.
        """
        from cmtool.convert.arc import fit_input_arc

        linkage = Linkage.four_bar(
            ground_mm=self.ground_mm,
            input_mm=self.input_mm,
            coupler_mm=self.coupler_mm,
            output_mm=self.output_mm,
            coupler_point_mm=(self.coupler_x_mm, self.coupler_y_mm),
            input_angle_deg=self.input_angle_deg,
            branch=self.branch,
            name=self.name,
        )
        if self.arc_start_deg is not None and self.arc_end_deg is not None:
            linkage.input_range_deg = (self.arc_start_deg, self.arc_end_deg)
        elif self.swing_deg is not None:
            half = self.swing_deg / 2.0
            linkage.input_range_deg = (self.input_angle_deg - half, self.input_angle_deg + half)
        else:
            fit = fit_input_arc(linkage, max_joint_excursion_deg=self.target_excursion_deg)
            linkage.input_range_deg = fit.input_range_deg
        return linkage


def _convert(params: DesignParams, linkage: Linkage) -> CompliantMechanism:
    """Convert with every option the page exposes."""
    from cmtool.api import convert

    return convert(
        linkage,
        flexures=params.flexure_type,
        material=params.material,
        printer=params.printer,
        input_range_deg=linkage.input_range_deg,
        thickness_mm=params.thickness_mm,
        flexure_length_mm=params.flexure_length_mm,
        width_mm=params.width_mm,
        youngs_modulus_mpa=params.youngs_modulus_mpa,
        allowable_strain=params.allowable_strain,
        strain_safety_factor=params.strain_safety_factor,
        placement=params.placement,
        unstressed_at=params.unstressed_at,
    )


def solve(params: DesignParams) -> dict[str, Any]:
    """Convert, simulate and assemble everything the UI draws.

    Returns a plain dictionary so the caller can serialise it without knowing
    about the scene types. Warnings are captured rather than printed: a
    placeholder warning belongs on the page, where it cannot be missed, not in
    the terminal the user is not looking at.
    """
    from cmtool.viz.scene import build_scene

    params.validate()
    linkage = params.to_linkage()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        mechanism = _convert(params, linkage)
        scene = build_scene(
            mechanism,
            n_steps=params.n_steps,
            include=tuple(params.solvers),
        )

    feasibility = mechanism.feasibility
    binding = feasibility.binding_joint

    joints = {
        name: {
            "excursion_deg": sized.excursion_deg,
            "max_bend_deg": sized.max_bend_deg,
            "length_mm": sized.geometry.length_mm,
            "thickness_mm": sized.geometry.thickness_mm,
            "min_length_strain_mm": sized.min_length_strain_mm,
            "max_length_geometric_mm": sized.max_length_geometric_mm,
            "utilisation": sized.utilisation,
            "peak_strain": sized.strain.peak_strain,
            "feasible": sized.feasible,
            "limit_reason": sized.limit_reason,
            "shortest_adjacent_link_mm": sized.shortest_adjacent_link_mm,
            "prbm_model": sized.prbm_model,
            "stiffness_nmm_per_rad": sized.stiffness_nmm_per_rad,
        }
        for name, sized in mechanism.sizing.items()
    }

    return {
        "params": params.to_dict(),
        "cache_key": params.cache_key,
        "scene": scene.to_dict(),
        "feasibility": {
            "feasible": feasibility.feasible,
            "binding_joint": binding,
            "max_utilisation": feasibility.max_utilisation,
            "why": _why(feasibility),
            "allowable_strain": feasibility.allowable_strain,
            "strain_safety_factor": feasibility.strain_safety_factor,
            "all_small_length": feasibility.all_small_length,
            "prbm_notes": feasibility.prbm_notes(),
            "reasons": feasibility.reasons(),
            "joints": joints,
        },
        "used": {
            "thickness_mm": mechanism.diagnostics["thickness_mm"],
            "width_mm": mechanism.diagnostics["width_mm"],
            "youngs_modulus_mpa": mechanism.diagnostics["youngs_modulus_MPa"],
            "allowable_strain": feasibility.allowable_strain,
        },
        "grashof": mechanism.diagnostics["grashof"],
        "transmission_angle_min_deg": mechanism.diagnostics["transmission_angle_min_deg"],
        "comparison": _compare_models(scene, mechanism),
        "strain_margin": _strain_margin(scene, feasibility.allowable_strain),
        "arc_deg": list(mechanism.input_range_deg),
        "reference_input_deg": mechanism.reference_input_deg,
        "is_physical": scene.provenance.is_physical,
        "caveat": scene.caveat,
        "placeholders": list(scene.provenance.placeholders_used),
        "warnings": sorted({str(w.message) for w in caught}),
    }


def _why(feasibility: Any) -> str:
    """Say in one or two sentences what decides whether this can be built."""
    sizing = feasibility.joints[feasibility.binding_joint]
    joint = feasibility.binding_joint
    need, room = sizing.min_length_strain_mm, sizing.max_length_geometric_mm
    length = sizing.geometry.length_mm
    if not sizing.fits_geometrically:
        return (
            f"Joint {joint} has to bend {sizing.max_bend_deg:.1f}° each way. That takes a "
            f"flexure at least {need:.1f} mm long, and only {room:.1f} mm fits on the "
            f"{sizing.shortest_adjacent_link_mm:.0f} mm link next to it."
            if need > room
            else f"The {length:.1f} mm flexure at joint {joint} is longer than the {room:.1f} mm "
            "that fits on the link next to it."
        )
    failing = [n for n, s in feasibility.joints.items() if not s.strain_ok]
    if failing:
        worst = max(failing, key=lambda n: feasibility.joints[n].strain.peak_strain)
        bad = feasibility.joints[worst]
        return (
            f"The flexure at joint {worst} is too short: it strains "
            f"{bad.strain.peak_strain * 100:.2f}% and needs at least "
            f"{bad.min_length_strain_mm:.1f} mm to stay inside the limit."
        )
    return (
        f"Joint {joint} is the tightest. It bends {sizing.max_bend_deg:.1f}° each way, which "
        f"needs a flexure of {need:.1f} mm, and {room:.1f} mm fits: "
        f"{sizing.utilisation * 100:.0f}% of the room is used."
    )


def _compare_models(scene: Any, mechanism: Any) -> dict[str, Any]:
    """Put the pseudo-rigid-body and beam results side by side, same quantities."""
    allowable = mechanism.feasibility.allowable_strain
    out: dict[str, Any] = {}
    for key in ("prbm", "fea"):
        series = scene.models.get(key)
        if series is None:
            continue
        if key == "fea":
            strain = {j: max(max(f.flexure_strain[j]) for f in series.frames) for j in scene.joints}
        else:
            strain = {j: s.strain.peak_strain for j, s in mechanism.sizing.items()}
        worst = max(strain, key=lambda j: strain[j])
        offset = series.deviation_mm
        out[key] = {
            "peak_torque_nmm": max(abs(t) for t in series.torque_nmm or [0.0]),
            "peak_strain": strain[worst],
            "peak_strain_joint": worst,
            "strain_margin": allowable / strain[worst] if strain[worst] else None,
            "path_offset_max_mm": max(offset) if offset else None,
        }
    return out


def _strain_margin(scene: Any, allowable: float) -> dict[str, Any]:
    """Worst flexure strain over the arc, and how much of the allowable it uses."""
    fea = scene.models.get("fea")
    if fea is None or not fea.frames:
        return {"available": False, "reason": "no beam FEA in this run"}
    peaks = {
        joint: max(max(frame.flexure_strain[joint]) for frame in fea.frames)
        for joint in scene.joints
    }
    worst = max(peaks, key=lambda j: peaks[j])
    return {
        "available": True,
        "peak_strain": peaks,
        "worst_joint": worst,
        "worst_strain": peaks[worst],
        "allowable_strain": allowable,
        "utilisation": peaks[worst] / allowable,
        "margin": allowable / peaks[worst] if peaks[worst] else None,
        "allowable_is_placeholder": scene.allowable_strain_is_placeholder,
    }


def safe_name(value: Any) -> str:
    """Reduce a design's name to something every file system accepts."""
    cleaned = re.sub(r"[^\w.-]+", "_", str(value or "")).strip("._")
    return cleaned[:60] or "design"


def design_file(name: str) -> Path:
    """Find a bundled example, in the repository or in the installed package.

    Raises
    ------
    KeyError
        If the preset is unknown, naming the ones that exist.
    """
    if name not in PRESETS:
        raise KeyError(f"unknown preset {name!r}; choose from {sorted(PRESETS)}")
    repository = Path(__file__).resolve().parents[3] / "examples" / "designs"
    for folder in (repository, bundled_data("designs")):
        if folder is not None and (folder / f"{name}.json").is_file():
            return folder / f"{name}.json"
    raise FileNotFoundError(f"the example {name!r} is missing from this installation")


def preset_params(name: str) -> DesignParams:
    """Load an example design into editable parameters."""
    return params_from_linkage(Linkage.from_json(design_file(name)))


def params_from_linkage(linkage: Linkage) -> DesignParams:
    """Turn a saved four-bar into the page's parameters.

    The page draws every design in one frame, with joint A at the origin, D on the
    +x axis and the linkage in the pose it is printed in (the middle of its arc), so a
    file saved in another frame or pose is moved into that one. Lengths are rounded to
    a millionth of a millimetre: rebuilt from coordinates, 44 comes back as
    44.00000000000001, and a field full of float noise is unusable.
    """
    if set(linkage.joints) != {"A", "B", "C", "D"} or len(linkage.bodies) != 4:
        raise ValueError("this page only handles four-bar linkages with joints A, B, C and D")
    from cmtool.kinematics.base import solver_for

    output = next(iter(linkage.outputs.values()), None)
    joints = {n: j.position_mm for n, j in linkage.joints.items()}
    point = output.position_mm if output else (joints["B"] + joints["C"]) / 2.0
    arc = linkage.input_range_deg
    if arc is not None:
        middle = float(np.radians((arc[0] + arc[1]) / 2.0))
        arm = joints["B"] - joints["A"]
        if abs(float(wrap_to_pi(middle - np.arctan2(arm[1], arm[0])))) > 1e-7:
            state = solver_for(linkage).solve(linkage, np.array([middle]))[0]
            joints = state.joint_positions_mm
            point = state.output_points_mm[output.name] if output else point

    base = joints["D"] - joints["A"]
    turn = float(np.arctan2(base[1], base[0]))
    local = {n: rotation_matrix(-turn) @ (p - joints["A"]) for n, p in joints.items()}
    tracked = rotation_matrix(-turn) @ (np.asarray(point) - joints["A"])
    side = cross2(local["D"] - local["B"], local["C"] - local["B"])

    def length(first: str, second: str) -> float:
        return round(float(np.linalg.norm(local[second] - local[first])), 6)

    angle = float(np.degrees(np.arctan2(local["B"][1], local["B"][0])))
    return DesignParams(
        ground_mm=length("A", "D"),
        input_mm=length("A", "B"),
        coupler_mm=length("B", "C"),
        output_mm=length("C", "D"),
        coupler_x_mm=round(float(tracked[0]), 6),
        coupler_y_mm=round(float(tracked[1]), 6),
        input_angle_deg=round(angle, 6),
        branch=1 if side > 0.0 else -1,
        swing_deg=round(abs(arc[1] - arc[0]), 6) if arc else None,
        name=safe_name(linkage.name),
    )


def load_design(data: dict[str, Any]) -> DesignParams:
    """Open a file saved by the page or by the command line, whichever it is."""
    if not isinstance(data, dict):
        raise ValueError("that file is not a design: expected a JSON object")
    if "joints" in data and "bodies" in data:
        try:
            linkage = Linkage.from_dict(data)
        except (KeyError, TypeError, IndexError) as exc:
            raise ValueError(f"that linkage file is incomplete: {exc}") from exc
        return params_from_linkage(linkage)
    if not {"ground_mm", "input_mm", "coupler_mm", "output_mm"} <= set(data):
        raise ValueError("that file is not a design: it has no link lengths")
    return DesignParams.from_dict(data)


def flexure_matrices(params: DesignParams) -> dict[str, Any]:
    """First-order stiffness of every flexure in the design, two independent ways.

    Each flexure lies along +x with its clamped end at 0. ``theory`` is standard beam
    theory in closed form; ``solver`` is read off the nonlinear beam solver's tangent
    stiffness at rest, so the two share no formula.
    """
    from cmtool.flexures.compliance import flexure_compliance, numerical_compliance
    from cmtool.solvers.beam import BeamModel, BeamSection
    from cmtool.solvers.beam_fea import DEFAULT_FLEXURE_ELEMENTS

    mechanism = _convert(params, params.to_linkage())
    modulus = float(mechanism.diagnostics["youngs_modulus_MPa"])
    n = DEFAULT_FLEXURE_ELEMENTS
    joints: dict[str, Any] = {}
    for name, sized in mechanism.sizing.items():
        geometry = sized.geometry
        length = geometry.length_mm
        nodes = np.column_stack([np.linspace(0.0, length, n + 1), np.zeros(n + 1)])
        section = BeamSection.rectangular(geometry.thickness_mm, geometry.width_mm, modulus)
        model = BeamModel(nodes, [(i, i + 1) for i in range(n)], [section] * n)
        closed = flexure_compliance(geometry, modulus)
        points = {}
        for where, x in (("middle", length / 2.0), ("end", length)):
            theory = closed.at((x, 0.0))
            solver = numerical_compliance(model, [0], n, (x, 0.0))
            scale = np.sqrt(np.outer(np.diag(theory.matrix), np.diag(theory.matrix)))
            points[where] = {
                "compliance": theory.matrix.tolist(),
                "stiffness": theory.stiffness.tolist(),
                "solver_compliance": solver.matrix.tolist(),
                "largest_gap": float(np.max(np.abs(solver.matrix - theory.matrix) / scale)),
            }
        joints[name] = {
            "length_mm": length,
            "thickness_mm": geometry.thickness_mm,
            "width_mm": geometry.width_mm,
            "youngs_modulus_mpa": modulus,
            "ei_nmm2": section.ei,
            "ea_n": section.ea,
            "at": points,
        }
    return {"joints": joints}


def results_csv(result: dict[str, Any]) -> str:
    """Every curve on the page as one table, with the caveat on top."""
    scene = result["scene"]
    models = scene["models"]
    columns: list[tuple[str, list[float]]] = [
        ("input_angle_deg", scene["input_angles_deg"]),
        ("input_from_printed_deg", scene["input_sweep_deg"]),
    ]
    for key, model in models.items():
        columns.append((f"{key}_x_mm", [p[0] for p in model["path"]]))
        columns.append((f"{key}_y_mm", [p[1] for p in model["path"]]))
        if "torque_nmm" in model:
            columns.append((f"{key}_torque_Nmm", model["torque_nmm"]))
    if "fea" in models:
        for joint in scene["joints"]:
            peak = [max(f["strain"][joint]) for f in models["fea"]["frames"]]
            columns.append((f"fea_strain_{joint}", peak))
    lines = [f"# {result['caveat'] or 'prediction'}"]
    lines.append(",".join(name for name, _ in columns))
    lines += [
        ",".join(f"{values[i]:.6g}" for _, values in columns)
        for i in range(len(scene["input_angles_deg"]))
    ]
    return "\n".join(lines) + "\n"
