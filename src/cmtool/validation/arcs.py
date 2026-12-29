"""Meshing published mechanisms made of circular flexures and rigid links."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from cmtool.core.units import FloatArray
from cmtool.flexures.compliance import Compliance, circular_arc
from cmtool.solvers.beam import BeamModel, BeamSection, SolveOutcome, solve

#: How much stiffer a "rigid" link is than the flexures, in bending and in tension.
RIGID_FACTOR = 1.0e5


@dataclass(frozen=True)
class Arc:
    """A uniform circular flexure as the papers tabulate it, angles in radians."""

    centre_mm: tuple[float, float]
    radius_mm: float
    bisector_rad: float
    half_angle_rad: float
    ei_nmm2: float

    def compliance(self) -> Compliance:
        """Closed-form bending compliance."""
        return circular_arc(
            self.centre_mm, self.radius_mm, self.bisector_rad, self.half_angle_rad, self.ei_nmm2
        )

    def points(self, n: int) -> FloatArray:
        """``n + 1`` points along the arc, from ``bisector - gamma`` to ``+ gamma``."""
        angles = self.bisector_rad + np.linspace(-1.0, 1.0, n + 1) * self.half_angle_rad
        return np.asarray(self.centre_mm, dtype=float) + self.radius_mm * np.column_stack(
            [np.cos(angles), np.sin(angles)]
        )

    def split(self, count: int) -> list[Arc]:
        """Cut the arc into ``count`` equal pieces, in order of increasing angle."""
        half = self.half_angle_rad / count
        first = self.bisector_rad - self.half_angle_rad + half
        return [
            Arc(self.centre_mm, self.radius_mm, first + 2.0 * half * k, half, self.ei_nmm2)
            for k in range(count)
        ]


@dataclass
class Frame:
    """Collects nodes and elements, then hands them to the toolkit's beam solver."""

    reference_ei: float
    points: list[FloatArray] = field(default_factory=list)
    elements: list[tuple[int, int]] = field(default_factory=list)
    sections: list[BeamSection] = field(default_factory=list)

    def node(self, point: Sequence[float] | FloatArray) -> int:
        """Add a node."""
        self.points.append(np.asarray(point, dtype=float))
        return len(self.points) - 1

    def flexure(self, points: FloatArray, ei: Sequence[float] | float) -> tuple[int, int]:
        """Add an inextensible flexure through ``points``; return its end nodes."""
        count = len(points) - 1
        rigidity = np.broadcast_to(np.asarray(ei, dtype=float), (count,))
        ids = [self.node(p) for p in points]
        for k in range(count):
            self.elements.append((ids[k], ids[k + 1]))
            # Unit modulus: only EI and EA enter. The papers' theory has no axial
            # stretch, so EA is made large enough not to matter.
            self.sections.append(
                BeamSection(
                    area_mm2=RIGID_FACTOR * self.reference_ei,
                    second_moment_mm4=float(rigidity[k]),
                    youngs_modulus_mpa=1.0,
                )
            )
        return ids[0], ids[-1]

    def rigid(self, first: int, second: int) -> None:
        """Join two nodes with a link too stiff to matter."""
        if float(np.linalg.norm(self.points[first] - self.points[second])) < 1e-9:
            raise ValueError("a rigid link needs two distinct points")
        self.elements.append((first, second))
        self.sections.append(
            BeamSection(
                area_mm2=RIGID_FACTOR * self.reference_ei,
                second_moment_mm4=RIGID_FACTOR * self.reference_ei,
                youngs_modulus_mpa=1.0,
            )
        )

    def model(self) -> BeamModel:
        """Return the assembled model."""
        return BeamModel(np.asarray(self.points), self.elements, self.sections)


def displaced(
    frame: Frame,
    clamped: Sequence[int],
    loaded: int,
    load: Sequence[float],
    steps: int = 20,
) -> tuple[FloatArray, float]:
    """Large-deflection displacement and rotation of the loaded node."""
    model = frame.model()
    outcome: SolveOutcome = solve(
        model,
        fixed_dofs={model.dof(n, c): 0.0 for n in clamped for c in range(3)},
        loads={model.dof(loaded, c): float(load[c]) for c in range(3) if load[c] != 0.0},
        steps=steps,
    )
    start = model.dof(loaded, 0)
    u = outcome.displacement[start : start + 3]
    return np.asarray(u[:2], dtype=float), float(u[2])
