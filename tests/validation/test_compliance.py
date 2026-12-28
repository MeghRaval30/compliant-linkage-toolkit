"""First-order stiffness: closed forms, the beam solver, and published numbers.

Three independent routes to the same 3x3 matrix have to meet: textbook formulas
written out by hand here, the module's closed forms, and the tangent stiffness of the
nonlinear beam solver.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from cmtool.flexures import FlexureGeometry
from cmtool.flexures.compliance import (
    circular_arc,
    flexure_compliance,
    numerical_compliance,
    straight_beam,
)
from cmtool.solvers.beam import BeamModel, BeamSection
from cmtool.validation import published
from cmtool.validation.arcs import Arc, Frame

pytestmark = pytest.mark.validation

GEOMETRY = FlexureGeometry(thickness_mm=0.6, length_mm=8.0, width_mm=6.0)
E = 3500.0


def test_tip_compliance_is_the_textbook_cantilever():
    """L^3/3EI, L^2/2EI and L/EI at the free end, L/EA along the beam."""
    length, ei, ea = 8.0, E * 6.0 * 0.6**3 / 12.0, E * 6.0 * 0.6
    expected = np.array(
        [
            [length / ea, 0.0, 0.0],
            [0.0, length**3 / (3 * ei), length**2 / (2 * ei)],
            [0.0, length**2 / (2 * ei), length / ei],
        ]
    )
    tip = flexure_compliance(GEOMETRY, E).at((length, 0.0))
    np.testing.assert_allclose(tip.matrix, expected, rtol=1e-12, atol=1e-15)


def test_middle_is_the_centre_of_elasticity():
    """There a moment turns without moving and a force moves without turning."""
    ellipse = flexure_compliance(GEOMETRY, E).at((8.0, 0.0)).ellipse()
    assert ellipse.centre_mm == pytest.approx((4.0, 0.0))
    # The axial term sits in the same slot as b^2, hence the small minor axis.
    assert ellipse.major_mm == pytest.approx(8.0 / np.sqrt(12.0))


def test_beam_solver_gives_the_same_matrix():
    n = 8
    nodes = np.column_stack([np.linspace(0.0, 8.0, n + 1), np.zeros(n + 1)])
    section = BeamSection.rectangular(0.6, 6.0, E)
    model = BeamModel(nodes, [(i, i + 1) for i in range(n)], [section] * n)
    meshed = numerical_compliance(model, [0], n, (4.0, 0.0)).matrix
    np.testing.assert_allclose(
        meshed, flexure_compliance(GEOMETRY, E).matrix, rtol=1e-8, atol=1e-10
    )


@pytest.mark.parametrize("half_angle", [0.3, 1.0, 2.1, np.pi])
def test_arc_closed_form_matches_a_direct_integral(half_angle):
    """C = integral of v v^T dw, summed numerically over the arc."""
    centre, radius, bisector, ei = (3.0, -2.0), 11.0, 0.7, 250.0
    s = np.linspace(-half_angle, half_angle, 40001)
    x = centre[0] + radius * np.cos(bisector + s)
    y = centre[1] + radius * np.sin(bisector + s)
    v = np.stack([y, -x, np.ones_like(s)])  # observed at the origin
    products = v[:, None, :] * v[None, :, :] * radius / ei
    direct = np.trapezoid(products, s, axis=2)
    closed = circular_arc(centre, radius, bisector, half_angle, ei).at((0.0, 0.0)).matrix
    np.testing.assert_allclose(closed, direct, rtol=1e-6, atol=1e-6)


def test_a_shallow_arc_becomes_a_straight_beam():
    radius, half = 1.0e4, 5.0e-4
    arc = circular_arc((0.0, -radius), radius, np.pi / 2.0, half, 300.0)
    beam = straight_beam((-5.0, 0.0), (5.0, 0.0), 300.0)
    np.testing.assert_allclose(
        arc.at((0.0, 0.0)).matrix, beam.at((0.0, 0.0)).matrix, atol=1e-3 * beam.matrix[1, 1]
    )


def test_series_and_parallel_match_the_meshed_structure():
    first = Arc((0.0, 0.0), 20.0, 0.5, 0.7, 300.0)
    second = Arc((10.0, 35.0), 15.0, -0.4, 0.9, 200.0)
    for series in (True, False):
        frame, clamped, body = published._two_flexure_frame([first, second], series)
        meshed = numerical_compliance(frame.model(), clamped, body, (0.0, 0.0)).matrix
        closed = published._combined([first, second], series).matrix
        np.testing.assert_allclose(meshed, closed, atol=2e-3 * np.max(np.abs(closed)))


def test_a_rigid_link_needs_length():
    frame = Frame(reference_ei=1.0)
    with pytest.raises(ValueError, match="distinct"):
        frame.rigid(frame.node((0.0, 0.0)), frame.node((0.0, 0.0)))


class TestPublishedCases:
    """The claims printed in docs/validation.md, checked."""

    def test_projective_open_chain_needs_the_corrected_radius(self):
        corrected = published.projective_open_chain()
        assert all(abs(r["difference_pct"]) < 1.0 for r in corrected["rows"])
        printed = published._combined(published._arcs(published.OPEN_FLEXURES), True).matrix
        assert abs(printed[0, 0] / 90.0 - 1.0) > 0.25
        # The arc centre cannot be further from the ellipse centre than its radius.
        assert np.hypot(56.02 - 23.14, 2.10 + 5.35) > 26.79

    def test_projective_closed_chain(self):
        assert all(
            abs(r["difference_pct"]) < 1.5 for r in published.projective_closed_chain()["rows"]
        )

    def test_affine_theorem_holds_in_the_beam_solver(self):
        rows = published.affine_reshaping()["rows"]
        assert all(abs(r["difference_pct"]) < 0.01 for r in rows[:-1])
        assert rows[-1]["ours"] < 0.05

    def test_cantilever(self):
        assert all(abs(r["difference_pct"]) < 0.1 for r in published.cantilever()["rows"])

    @pytest.mark.slow
    def test_the_committed_report_is_current(self):
        """The report is generated; a change in the physics must change it."""
        committed = json.loads(
            Path("src/cmtool/ui/static/validation.json").read_text(encoding="utf-8")
        )
        fresh = published.run_all()
        assert [c["id"] for c in committed] == [c["id"] for c in fresh]
        for old, new in zip(committed, fresh, strict=True):
            assert [r["quantity"] for r in old["rows"]] == [r["quantity"] for r in new["rows"]]
            for a, b in zip(old["rows"], new["rows"], strict=True):
                assert a["ours"] == pytest.approx(b["ours"], rel=1e-2, abs=0.02)
        text = Path("docs/validation.md").read_text(encoding="utf-8")
        assert text == published.to_markdown(committed)
