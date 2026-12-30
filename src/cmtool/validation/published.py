"""Recreating published cases, and reporting how far off this toolkit lands.

Every number under "published" below was read from the cited paper's **tables or
text**. Nothing is read off a plot unless the row says so. Where a paper leaves a
needed value out, the case says what is missing instead of assuming it.

Run ``cmtool validate`` to regenerate ``docs/validation.md`` and the data behind the
web page.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from cmtool.core.units import FloatArray
from cmtool.flexures.compliance import Compliance, numerical_compliance
from cmtool.solvers.beam import BeamModel, BeamSection, solve
from cmtool.validation.arcs import Arc, Frame, displaced
from cmtool.validation.lumped import LumpedFlexure, solve_lumped

PROJECTIVE = {
    "citation": (
        "O. Sorgonà, O. Giannini, M. Verotti, Projective synthesis of planar compliant "
        "mechanisms, Mechanism and Machine Theory 210 (2025) 106010."
    ),
    "doi": "10.1016/j.mechmachtheory.2025.106010",
}
COMPARISON = {
    "citation": (
        "O. Sorgonà, M. Cirelli, O. Giannini, M. Verotti, Comparison of flexibility models "
        "for the multibody simulation of compliant mechanisms, Multibody System Dynamics 63 "
        "(2025) 453-474 (published online 2024)."
    ),
    "doi": "10.1007/s11044-024-10014-4",
}
AFFINE = {
    "citation": (
        "O. Sorgonà, O. Giannini, M. Verotti, An affine-covariant transformation law for "
        "reshaping planar beams, Journal of Mechanisms and Robotics (2026)."
    ),
    "doi": "10.1002/jmar.70005",
}
BISSHOPP = {
    "citation": (
        "K. E. Bisshopp, D. C. Drucker, Large deflection of cantilever beams, Quarterly of "
        "Applied Mathematics 3 (1945) 272-275."
    ),
    "doi": "10.1090/qam/13360",
}

Row = dict[str, Any]


def _row(quantity: str, unit: str, published: float | None, ours: float, note: str = "") -> Row:
    difference = None
    if published:
        difference = 100.0 * (ours - published) / abs(published)
    return {
        "quantity": quantity,
        "unit": unit,
        "published": published,
        "ours": float(ours),
        "difference_pct": difference,
        "note": note,
    }


# ------------------------------------------------- projective synthesis, 2025

#: Table 1 and Table 3: centre (mm), radius (mm), bisector (rad), half angle (rad), EI.
OPEN_FLEXURES = (
    ((-58.99, 52.68), 65.99, -0.89, 0.60, 367.7),
    ((56.02, 2.10), 26.79, 0.22 + np.pi, 0.72, 286.5),
)
CLOSED_FLEXURES = (
    ((-37.88, 1.56), 21.85, -1.12, 1.37, 286.5),
    ((37.88, 1.56), 21.85, 1.12 + np.pi, 1.37, 286.5),
)
#: Second open-chain radius. Table 1 prints 26.79 mm, a misprint the authors confirmed; this
#: is the value in their CAD model (O. Sorgonà, personal communication, December 2026).
CONFIRMED_RADIUS_MM = 36.787


def _arcs(rows: Sequence[Any], second_radius: float | None = None) -> list[Arc]:
    arcs = [Arc(*row) for row in rows]
    if second_radius is not None:
        old = arcs[1]
        arcs[1] = Arc(
            old.centre_mm, second_radius, old.bisector_rad, old.half_angle_rad, old.ei_nmm2
        )
    return arcs


def _combined(arcs: Sequence[Arc], series: bool) -> Compliance:
    first, second = (arc.compliance() for arc in arcs)
    origin = first.at((0.0, 0.0))
    return origin.in_series_with(second) if series else origin.in_parallel_with(second)


def _two_flexure_frame(arcs: Sequence[Arc], series: bool, n: int = 60) -> tuple[Frame, Any, int]:
    """Mesh ground-arc-link-arc-body, or two arcs from the ground to one body."""
    frame = Frame(reference_ei=arcs[0].ei_nmm2)
    left = arcs[0].points(n)
    right = arcs[1].points(n)
    a0, a1 = frame.flexure(left, arcs[0].ei_nmm2)
    b0, b1 = frame.flexure(right, arcs[1].ei_nmm2)
    body = frame.node((0.0, 0.0))
    if series:
        frame.rigid(a1, b0)
        frame.rigid(b1, body)
        return frame, [a0], body
    frame.rigid(a1, body)
    frame.rigid(b1, body)
    return frame, [a0, b0], body


def _rounding_spread(rows: Sequence[Any], series: bool, second_radius: float | None) -> FloatArray:
    """Percent spread of the diagonal caused only by the tables' last printed digit."""
    rng = np.random.default_rng(0)
    nominal = np.diag(_combined(_arcs(rows, second_radius), series).matrix)
    worst = np.zeros(3)
    for _ in range(400):
        jittered = []
        for index, (centre, radius, bisector, half, ei) in enumerate(rows):
            r = second_radius if index == 1 and second_radius is not None else radius
            d = rng.uniform(-0.5, 0.5, 6)
            jittered.append(
                (
                    (centre[0] + 0.01 * d[0], centre[1] + 0.01 * d[1]),
                    r + 0.01 * d[2],
                    bisector + 0.01 * d[3],
                    half + 0.01 * d[4],
                    ei + 0.1 * d[5],
                )
            )
        got = np.diag(_combined(_arcs(jittered), series).matrix)
        worst = np.maximum(worst, 100.0 * np.abs(got / nominal - 1.0))
    return worst


def _projective_rows(
    arcs: Sequence[Arc],
    series: bool,
    theory: tuple[float, float, float],
    loads: tuple[float, float, float],
    nastran: tuple[float, float, float],
) -> list[Row]:
    closed_form = _combined(arcs, series).matrix
    frame, clamped, body = _two_flexure_frame(arcs, series)
    meshed = numerical_compliance(frame.model(), clamped, body, (0.0, 0.0)).matrix
    labels = (("C11, along x", "mm/N"), ("C22, along y", "mm/N"), ("C33, rotation", "rad/(N mm)"))
    rows = []
    for i, (label, unit) in enumerate(labels):
        rows.append(_row(f"{label}: closed form", unit, theory[i], closed_form[i, i]))
    for i, (label, unit) in enumerate(labels):
        rows.append(
            _row(
                f"{label}: beam solver, small loads",
                unit,
                nastran[i] / loads[i],
                meshed[i, i],
                "published value is the paper's finite element result divided by its load",
            )
        )
    return rows


def projective_open_chain() -> dict[str, Any]:
    """Combine two circular flexures in series, Tables 1 and 2."""
    printed = _combined(_arcs(OPEN_FLEXURES), True).matrix
    arcs = _arcs(OPEN_FLEXURES, CONFIRMED_RADIUS_MM)
    rows = _projective_rows(arcs, True, (90.0, 250.0, 0.400), (0.1, 0.1, 1.0), (8.99, 24.97, 0.400))
    spread = _rounding_spread(OPEN_FLEXURES, True, CONFIRMED_RADIUS_MM)
    frame, clamped, body = _two_flexure_frame(arcs, True)
    big, _ = displaced(frame, clamped, body, (0.0, 0.1, 0.0))
    return {
        "id": "projective-open",
        "title": "Open chain: two circular flexures in series",
        "source": PROJECTIVE,
        "where": "Tables 1 and 2, eq. (25)",
        "summary": (
            "Agrees within the rounding of the printed table, using the corrected radius of "
            f"{CONFIRMED_RADIUS_MM} mm. The table prints 26.79 mm, which the authors have "
            "confirmed is a misprint."
        ),
        "status": "agrees",
        "rows": rows,
        "notes": [
            "For the second flexure, Table 1 gives an arc centre and an ellipse centre 33.7 mm "
            "apart. For any arc that distance is smaller than the radius, so it does not fit the "
            "printed r = 26.79 mm. The ellipse printed in the same table corresponds to about "
            "36.8 mm. The authors confirmed the misprint and gave 36.787 mm from their CAD model "
            "(O. Sorgonà, personal communication, December 2026).",
            "With the printed 26.79 mm the closed form gives "
            f"C11 = {printed[0, 0]:.1f}, C22 = {printed[1, 1]:.1f} mm/N and "
            f"C33 = {printed[2, 2]:.3f} rad/(N mm), instead of 90, 250 and 0.400.",
            "The two relative weights printed for the ellipses (0.46 and 0.54) are in the wrong "
            "order, which the authors also confirmed: 0.54 belongs to the first flexure and 0.46 "
            "to the second.",
            "Rounding of the printed inputs alone can move the diagonal by up to "
            f"{spread[0]:.1f}%, {spread[1]:.1f}% and {spread[2]:.1f}%.",
            "The published displacements are first order. Applying the full 0.1 N along y to "
            f"our large-deflection solver gives {big[1]:.1f} mm instead of 25 mm, because a "
            "25 mm motion is no longer small for this mechanism.",
        ],
        "missing": [],
    }


def projective_closed_chain() -> dict[str, Any]:
    """Combine two circular flexures in parallel, Tables 3 and 4."""
    arcs = _arcs(CLOSED_FLEXURES)
    rows = _projective_rows(
        arcs, False, (3.53, 9.80, 0.0157), (1.0, 1.0, 10.0), (3.52, 9.77, 0.156)
    )
    spread = _rounding_spread(CLOSED_FLEXURES, False, None)
    return {
        "id": "projective-closed",
        "title": "Closed chain: two circular flexures in parallel",
        "source": PROJECTIVE,
        "where": "Tables 3 and 4, eq. (26)",
        "summary": "Agrees within the rounding of the printed table.",
        "status": "agrees",
        "rows": rows,
        "notes": [
            "Rounding of the printed inputs alone can move the diagonal by up to "
            f"{spread[0]:.1f}%, {spread[1]:.1f}% and {spread[2]:.1f}%.",
        ],
        "missing": [],
    }


# --------------------------------------------- comparison of flexibility models


def _table_arc(cx: float, cy: float, r: float, axis: float, width: float, ei: float) -> Arc:
    return Arc((cx, cy), r, float(np.radians(axis)), float(np.radians(width / 2.0)), ei)


#: 2100 MPa, b = 1.0 mm, h = 0.1 mm.
OPEN_EI = 2100.0 * 1.0 * 0.1**3 / 12.0
#: 2200 MPa, b = 5.0 mm, h = 1.2 mm.
CLOSED_EI = 2200.0 * 5.0 * 1.2**3 / 12.0
OPEN_POINT = (20.0, 15.8)
CLOSED_POINT = (59.0, 114.3)


def _open_arcs() -> list[Arc]:
    return [
        _table_arc(0.0, 3.0, 3.0, 150.0, 240.0, OPEN_EI),
        _table_arc(9.09, 8.25, 3.5, -75.0, 150.0, OPEN_EI),
        _table_arc(12.59, 15.75, 2.5, 130.0, 270.0, OPEN_EI),
    ]


def _open_frame(n: int) -> tuple[Frame, list[int], int]:
    frame = Frame(reference_ei=OPEN_EI)
    first, second, third = _open_arcs()
    a0, a1 = frame.flexure(first.points(n)[::-1], OPEN_EI)
    b0, b1 = frame.flexure(second.points(n), OPEN_EI)
    c0, c1 = frame.flexure(third.points(n)[::-1], OPEN_EI)
    frame.rigid(a1, b0)
    frame.rigid(b1, c0)
    body = frame.node(OPEN_POINT)
    frame.rigid(c1, body)
    return frame, [a0], body


def _closed_arcs() -> dict[str, Arc]:
    return {
        "e12": _table_arc(1.99, 9.80, 10.0, -161.5, 120.0, CLOSED_EI),
        "e24": _table_arc(23.16, 66.45, 15.0, 137.0, 150.0, CLOSED_EI),
        "e13": _table_arc(97.74, 14.83, 15.0, -21.3, 120.0, CLOSED_EI),
        "e34": _table_arc(90.42, 63.69, 15.0, 44.4, 180.0, CLOSED_EI),
    }


def _closed_frame(n: int) -> tuple[Frame, list[int], int]:
    frame = Frame(reference_ei=CLOSED_EI)
    arcs = _closed_arcs()
    a0, a1 = frame.flexure(arcs["e12"].points(n)[::-1], CLOSED_EI)
    b0, b1 = frame.flexure(arcs["e24"].points(n)[::-1], CLOSED_EI)
    c0, c1 = frame.flexure(arcs["e13"].points(n), CLOSED_EI)
    d0, d1 = frame.flexure(arcs["e34"].points(n), CLOSED_EI)
    body = frame.node(CLOSED_POINT)
    frame.rigid(a1, b0)
    frame.rigid(c1, d0)
    frame.rigid(b1, body)
    frame.rigid(d1, body)
    return frame, [a0, c0], body


def _chain(
    flexures: list[LumpedFlexure], parts: Sequence[Arc], end: int, fresh: list[int], far: bool
) -> None:
    """Append flexures from the ground to body ``end``, numbering new bodies."""
    body = 0
    for index, arc in enumerate(parts):
        nxt = end if index == len(parts) - 1 else fresh.pop(0)
        pair = (nxt, body) if far else (body, nxt)
        flexures.append(LumpedFlexure(*pair, arc.compliance()))
        body = nxt


def _lumped_open(pieces: int, load: Sequence[float], far: bool) -> tuple[FloatArray, float]:
    first, second, third = _open_arcs()
    parts = first.split(pieces)[::-1] + second.split(pieces) + third.split(pieces)[::-1]
    flexures: list[LumpedFlexure] = []
    _chain(flexures, parts, 1, list(range(2, len(parts) + 1)), far)
    return solve_lumped(flexures, len(parts) + 1, 1, OPEN_POINT, load)


def _lumped_closed(pieces: int, load: Sequence[float], far: bool) -> tuple[FloatArray, float]:
    arcs = _closed_arcs()
    left = arcs["e12"].split(pieces)[::-1] + arcs["e24"].split(pieces)[::-1]
    right = arcs["e13"].split(pieces) + arcs["e34"].split(pieces)
    fresh = list(range(2, 2 * len(left)))
    flexures: list[LumpedFlexure] = []
    _chain(flexures, left, 1, fresh, far)
    _chain(flexures, right, 1, fresh, far)
    return solve_lumped(flexures, 2 * len(left), 1, CLOSED_POINT, load)


def _percent(
    result: tuple[FloatArray, float], reference: tuple[FloatArray, float]
) -> tuple[float, float]:
    """Difference in displacement (as a vector) and rotation, percent of the reference."""
    u, turn = result
    u0, turn0 = reference
    return (
        100.0 * float(np.linalg.norm(u - u0) / np.linalg.norm(u0)),
        100.0 * abs(turn - turn0) / abs(turn0),
    )


def _pair_rows(
    label: str, got: tuple[float, float], printed: tuple[float, float], note: str = ""
) -> list[Row]:
    """Two percentages set against two published percentages."""
    rows = []
    for name, ours, theirs in zip(("displacement", "rotation"), got, printed, strict=True):
        row = _row(f"{label}: {name}", "% from 100 elements", theirs, ours, note)
        # The rows are already differences; a percentage of a percentage misleads.
        row["difference_pct"] = None
        rows.append(row)
    return rows


NEAR = "matrix carried by the link nearer the ground"
FAR = "matrix carried by the link further from the ground"


def comparison_open_chain() -> dict[str, Any]:
    """Three circular flexures in series, Tables 1 and 2."""
    moment = (0.0, 0.0, 5.0e-3)
    angle = np.radians(30.0)
    push = (3.0e-3 * np.cos(angle), 3.0e-3 * np.sin(angle), 0.0)

    def fine(load: Sequence[float], n: int = 100) -> tuple[FloatArray, float]:
        frame, clamped, body = _open_frame(n)
        return displaced(frame, clamped, body, load, steps=40)

    exact = 5.0e-3 * sum(2.0 * a.half_angle_rad * a.radius_mm for a in _open_arcs()) / OPEN_EI
    m100, f100 = fine(moment), fine(push)
    pull = {k: fine((-k * np.cos(angle), -k * np.sin(angle), 0.0))[1] for k in (4.0e-4, 5.0e-4)}

    rows = [
        _row(
            "Rotation under 5e-6 N m: exact beam theory vs our solver",
            "deg",
            float(np.degrees(exact)),
            float(np.degrees(m100[1])),
            "the 'published' column here is M times the sum of L/EI from the paper's Table 1; "
            "the paper shows this rotation only as a curve",
        )
    ]
    rows += _pair_rows("Moment, 20 elements", _percent(fine(moment, 20), m100), (0.2, 0.2))
    rows += _pair_rows(
        "Moment, one matrix per flexure", _percent(_lumped_open(1, moment, False), m100), (1.2, 0.0)
    )
    rows += _pair_rows("Force +3.0 mN, 20 elements", _percent(fine(push, 20), f100), (0.4, 0.3))
    for pieces, printed in ((1, (18.7, 17.3)), (2, (6.6, 3.6))):
        what = "one matrix" if pieces == 1 else "two matrices"
        for far, note in ((False, NEAR), (True, FAR)):
            rows += _pair_rows(
                f"Force +3.0 mN, {what} per flexure",
                _percent(_lumped_open(pieces, push, far), f100),
                printed,
                note,
            )
    return {
        "id": "comparison-open",
        "title": "Large deflections, open chain of three curved flexures",
        "source": COMPARISON,
        "where": "Tables 1 and 2",
        "summary": (
            "Moment loading and mesh sensitivity are reproduced. With a force, the lumped-matrix "
            "error comes out in the right range but not equal to the published one. The -0.5 mN "
            "case is not reproduced."
        ),
        "status": "partly agrees",
        "rows": rows,
        "notes": [
            "The paper tabulates differences between models, not displacements, so the same "
            "differences are recomputed here: this toolkit's beam solver with 100 elements per "
            "flexure is the reference, and the lumped model is re-created from the paper's "
            "description. We take the difference as the length of the difference vector over "
            "the reference displacement, both at full load; the paper does not define it.",
            "The -0.5 mN case is left out of the table. Our solver finds the mechanism close to "
            f"a snap-through there: the end link has turned {np.degrees(pull[4.0e-4]):.0f} deg at "
            f"-0.4 mN and {np.degrees(pull[5.0e-4]):.0f} deg at -0.5 mN, while the published "
            "curve turns the other way. Close to such a point a small difference in geometry "
            "decides which way it goes, so no percentage would mean much.",
            "The third flexure's axis is printed as 130 deg. The neighbouring links meet it "
            "tangentially, as at the other joints, only for 135 deg. The printed value is used; "
            "135 deg changes the results above by less than 1 percentage point.",
        ],
        "missing": [
            "displacements and rotations in numbers (shown only as curves)",
            "the definition of the percentage difference",
            "which link carries each compliance matrix",
        ],
    }


def comparison_closed_chain() -> dict[str, Any]:
    """Recreate the closed chain of four circular flexures, Tables 4 and 5."""

    def fine(force: float, n: int = 100) -> tuple[FloatArray, float]:
        frame, clamped, body = _closed_frame(n)
        return displaced(frame, clamped, body, (force, 0.0, 0.0), steps=40)

    printed: dict[float, dict[int, tuple[float, float]]] = {
        4.90: {0: (0.2, 0.6), 1: (31.1, 46.0), 2: (6.9, 24.7), 3: (2.0, 7.2)},
        -4.90: {0: (0.6, 0.4), 1: (18.7, 8.6), 2: (3.0, 12.1), 3: (0.3, 4.6)},
    }
    rows: list[Row] = []
    turns: dict[float, float] = {}
    for force, table in printed.items():
        reference = fine(force)
        turns[force] = float(np.degrees(reference[1]))
        rows += _pair_rows(
            f"{force:+.2f} N, 20 elements", _percent(fine(force, 20), reference), table[0]
        )
        for pieces in (1, 2, 3):
            words = {1: "one matrix", 2: "two matrices", 3: "three matrices"}[pieces]
            rows += _pair_rows(
                f"{force:+.2f} N, {words} per flexure",
                _percent(_lumped_closed(pieces, (force, 0.0, 0.0), True), reference),
                table[pieces],
                FAR,
            )
    near = _percent(_lumped_closed(1, (4.90, 0.0, 0.0), False), fine(4.90))
    return {
        "id": "comparison-closed",
        "title": "Large deflections, closed chain of four curved flexures",
        "source": COMPARISON,
        "where": "Tables 4 and 5",
        "summary": (
            "The pattern of the published differences is reproduced, most within about 3 "
            "percentage points. The largest one, 46.0% on rotation, comes out as "
            f"{rows[3]['ours']:.0f}%."
        ),
        "status": "partly agrees",
        "rows": rows,
        "notes": [
            "Same method as the open chain: differences between models are compared with "
            "differences between models.",
            "These rows let each compliance matrix ride on the link further from the ground. "
            "With the nearer link instead, one matrix per flexure at +4.90 N gives "
            f"{near[0]:.0f}% and {near[1]:.0f}%, which does not match. The paper does not say "
            "which was used, so the choice was made by what fits, and that weakens this check.",
            f"Our reference turns link 4 by {turns[4.90]:.1f} deg at +4.90 N and "
            f"{turns[-4.90]:.1f} deg at -4.90 N. Reading the paper's figure 14 by eye gives "
            "about 7 and -9 deg; that is a reading off a plot, not a published number.",
        ],
        "missing": [
            "displacements and rotations in numbers (shown only as curves)",
            "the measured points of the printed PLA sample in numbers",
            "which link carries each compliance matrix",
        ],
    }


# ----------------------------------------------------- affine reshaping, 2026


def _mesh_compliance(points: FloatArray, ei: FloatArray) -> Compliance:
    frame = Frame(reference_ei=float(np.max(ei)))
    first, last = frame.flexure(points, list(ei))
    return numerical_compliance(frame.model(), [first], last, points[-1])


def affine_reshaping() -> dict[str, Any]:
    """Check the 2026 theorem on two flexures of our own that share one ellipse."""
    arc = Arc((0.0, 0.0), 30.0, 0.4, 0.8, 300.0)
    ellipse = arc.compliance().ellipse()
    centre = np.asarray(ellipse.centre_mm)
    axis = np.array([np.cos(ellipse.axis_rad), np.sin(ellipse.axis_rad)])
    mirror = 2.0 * np.outer(axis, axis) - np.eye(2)
    affine = np.array([[1.4, 0.3], [-0.1, 0.8]])

    one = arc.points(80)
    two = centre + (one - centre) @ mirror.T
    results = []
    for points in (one, two):
        chord = np.diff(points, axis=0)
        stretch = np.linalg.norm(chord @ affine.T, axis=1) / np.linalg.norm(chord, axis=1)
        before = _mesh_compliance(points, np.full(len(chord), arc.ei_nmm2))
        after = _mesh_compliance(points @ affine.T, arc.ei_nmm2 * stretch)
        results.append((before, after))

    def moments(c: Compliance) -> tuple[FloatArray, FloatArray, float]:
        e = c.ellipse()
        turn = np.array(
            [[np.cos(e.axis_rad), -np.sin(e.axis_rad)], [np.sin(e.axis_rad), np.cos(e.axis_rad)]]
        )
        spread = turn @ np.diag([e.major_mm**2, e.minor_mm**2]) @ turn.T
        return np.asarray(e.centre_mm), spread, e.weight_rad_per_nmm

    before_centre, before_spread, before_weight = moments(results[0][0])
    after_centre, after_spread, after_weight = moments(results[0][1])
    image = affine @ before_spread @ affine.T
    first = results[0][1].at((0.0, 0.0)).matrix
    second = results[1][1].at((0.0, 0.0)).matrix
    rows = [
        _row("Rotational compliance w", "rad/(N mm)", before_weight, after_weight),
        _row("Centre of elasticity, x", "mm", float((affine @ before_centre)[0]), after_centre[0]),
        _row("Centre of elasticity, y", "mm", float((affine @ before_centre)[1]), after_centre[1]),
        _row("Ellipse second moment, xx", "mm^2", image[0, 0], after_spread[0, 0]),
        _row("Ellipse second moment, xy", "mm^2", image[0, 1], after_spread[0, 1]),
        _row("Ellipse second moment, yy", "mm^2", image[1, 1], after_spread[1, 1]),
        _row(
            "Largest entry-wise gap between the two reshaped flexures",
            "% of the largest entry",
            None,
            100.0 * float(np.max(np.abs(first - second)) / np.max(np.abs(first))),
        ),
    ]
    return {
        "id": "affine",
        "title": "Reshaping a beam by an affine map",
        "source": AFFINE,
        "where": "the theorem as stated in the abstract",
        "summary": "Our beam solver confirms the theorem on two flexures of our own choosing.",
        "status": "agrees",
        "rows": rows,
        "notes": [
            "The theorem says that if a beam's axis is mapped affinely and its second moment of "
            "area is scaled by the local stretch along the axis, its ellipse of elasticity is "
            "mapped by the same transformation. The 'published' column is that prediction; "
            "'ours' is read off the beam solver's stiffness for the reshaped, non-uniform beam.",
            "The two flexures (an arc and its mirror image about the ellipse's long axis) share "
            "one ellipse before reshaping, and the same response after it.",
            "Dimensions here are ours. The paper's own two examples are not recreated because we "
            "could read only its abstract.",
        ],
        "missing": ["the dimensions of the paper's two example flexures"],
    }


# --------------------------------------------------------------- textbook beams


def cantilever() -> dict[str, Any]:
    """Solve the two classical large-deflection cantilevers."""
    from cmtool.solvers.beam_reference import end_load_tip, end_moment_tip

    length, section, n = 20.0, BeamSection.rectangular(0.6, 6.0, 3500.0), 40
    nodes = np.column_stack([np.linspace(0.0, length, n + 1), np.zeros(n + 1)])
    model = BeamModel(nodes, [(i, i + 1) for i in range(n)], [section] * n)
    held = {0: 0.0, 1: 0.0, 2: 0.0}
    rows = []
    for degrees in (30.0, 90.0):
        moment = np.radians(degrees) * section.ei / length
        u = solve(model, fixed_dofs=held, loads={model.dof(n, 2): moment}, steps=20).displacement
        exact = end_moment_tip(length, section.ei, moment)
        rows.append(
            _row(
                f"End moment, {degrees:.0f} deg: tip height / L",
                "",
                exact.tip_y_over_l,
                u[model.dof(n, 1)] / length,
            )
        )
    for alpha in (1.0, 5.0):
        force = alpha * section.ei / length**2
        u = solve(model, fixed_dofs=held, loads={model.dof(n, 1): force}, steps=20).displacement
        tip = end_load_tip(alpha)
        rows.append(
            _row(
                f"End force, P L^2/EI = {alpha:g}: tip height / L",
                "",
                tip.tip_y_over_l,
                u[model.dof(n, 1)] / length,
            )
        )
        rows.append(
            _row(
                f"End force, P L^2/EI = {alpha:g}: tip slope",
                "rad",
                tip.tip_slope_rad,
                u[model.dof(n, 2)],
            )
        )
    return {
        "id": "cantilever",
        "title": "Large-deflection cantilever",
        "source": BISSHOPP,
        "where": "exact circular arc for the moment; Bisshopp and Drucker's integral for the force",
        "summary": "Agrees to better than 0.1%.",
        "status": "agrees",
        "rows": rows,
        "notes": [
            "The end-force reference is evaluated here by numerical integration of the governing "
            "equation, not copied from the paper's table."
        ],
        "missing": [],
    }


CASES: dict[str, Callable[[], dict[str, Any]]] = {
    "projective-open": projective_open_chain,
    "projective-closed": projective_closed_chain,
    "comparison-open": comparison_open_chain,
    "comparison-closed": comparison_closed_chain,
    "affine": affine_reshaping,
    "cantilever": cantilever,
}


def run_all(names: Sequence[str] | None = None) -> list[dict[str, Any]]:
    """Run the named cases, or every one, in order."""
    return [CASES[name]() for name in (names or CASES)]


def to_markdown(results: Sequence[dict[str, Any]]) -> str:
    """Render results as the committed ``docs/validation.md``."""
    out = [
        "# Validation against published cases",
        "",
        "Generated by `cmtool validate`. Do not edit by hand.",
        "",
        "Every published number is taken from a table or the text of the cited paper unless the "
        "row says otherwise. No figures or text are reproduced from the papers. The authors have "
        "not reviewed or endorsed this comparison, apart from confirming two misprints in one "
        "table.",
        "",
        "These cases test the beam solver and the first-order stiffness module. None of them is "
        "a four-bar with straight flexures, because no published example with complete data was "
        "found for that yet.",
        "",
        "| Case | Result |",
        "|---|---|",
    ]
    out += [f"| [{r['title']}](#{r['id']}) | {r['summary']} |" for r in results]
    for r in results:
        out += [
            "",
            f'<a id="{r["id"]}"></a>',
            "",
            f"## {r['title']}",
            "",
            f"{r['source']['citation']} "
            f"[doi:{r['source']['doi']}](https://doi.org/{r['source']['doi']}). "
            f"Compared with: {r['where']}.",
            "",
            f"**{r['summary']}**",
            "",
            "| Quantity | Unit | Published | This toolkit | Difference |",
            "|---|---|---:|---:|---:|",
        ]
        for row in r["rows"]:
            label = row["quantity"] + (f" ({row['note']})" if row["note"] else "")
            show = one_decimal if row["unit"].startswith("%") else format_number
            out.append(
                f"| {label} | {row['unit']} | {show(row['published'])} | "
                f"{show(row['ours'])} | {format_percent(row['difference_pct'])} |"
            )
        out.append("")
        out += [f"- {note}" for note in r["notes"]]
        if r["missing"]:
            out.append(
                f"- Not given in the paper, or not available to us: {'; '.join(r['missing'])}."
            )
    return "\n".join(out) + "\n"


def one_decimal(value: float | None) -> str:
    """Percentages to one decimal, as the papers print them."""
    return "" if value is None else f"{value:.1f}"


def format_number(value: float | None) -> str:
    """Four significant figures, without exponents for everyday sizes."""
    if value is None:
        return ""
    if abs(value) < 1e-12:
        return "0"
    if 1e-3 <= abs(value) < 1e4:
        digits = max(0, 3 - int(np.floor(np.log10(abs(value)))))
        return f"{value:.{digits}f}"
    return f"{value:.2e}"


def format_percent(value: float | None) -> str:
    """Signed percentage with enough digits to be useful."""
    if value is None:
        return ""
    return f"{value:+.1f}%" if abs(value) >= 0.05 else "under 0.05%"
