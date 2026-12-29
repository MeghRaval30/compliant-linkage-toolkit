r"""First-order load-displacement behaviour of a planar flexure.

A flexure clamped at one end and loaded at a point ``Q`` rigidly attached to its
other end moves, for small loads, by

.. math::

    \begin{bmatrix} \delta_x \\ \delta_y \\ \theta \end{bmatrix}
    = C \begin{bmatrix} f_x \\ f_y \\ m \end{bmatrix},
    \qquad K = C^{-1}.

``C`` is the 3x3 **compliance matrix** at ``Q`` and ``K`` the **stiffness matrix**.
Everything here is standard small-deflection Euler-Bernoulli beam theory: bending
always, axial stretch when an axial rigidity is given, no transverse shear.

Bending
-------
A slice ``ds`` at ``r`` carries the moment ``m + (Q - r) x f`` and turns the rest of
the beam by that moment times ``dw = ds / (E I)``. Collecting terms,

.. math::

    C = \int v v^T \, dw, \qquad v = (-(Q_y - r_y),\; Q_x - r_x,\; 1).

So ``C`` is built from the zeroth, first and second moments of the "elastic weight"
``dw`` spread along the axis. Taking ``Q`` at the centroid of that weight and the
axes along its principal directions makes the bending part diagonal,
``diag(w b^2, w a^2, w)``: the *ellipse of elasticity*. The closed forms used for a
circular arc are eqs. (1) to (5) of Sorgona et al. (2024),
doi:10.1007/s11044-024-10014-4; the straight beam is their ``gamma -> 0`` limit,
``a = L / sqrt(12)``, ``b = 0``.

What it does not cover
----------------------
First order only. Once a flexure has turned through more than a few degrees the
matrix at the undeformed pose is no longer the tangent stiffness; that is what the
nonlinear beam solver is for, and :func:`numerical_compliance` reads the same matrix
off that solver as an independent check.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from cmtool.core.units import FloatArray, rotation_matrix
from cmtool.flexures.base import FlexureGeometry


@dataclass(frozen=True)
class EllipseOfElasticity:
    """Centre, semi-axes and weight of the bending compliance of one suspension.

    Attributes
    ----------
    centre_mm
        Centre of elasticity. A pure moment turns the body about this point; a force
        through it moves the body without turning it.
    major_mm, minor_mm
        Semi-axes ``a >= b``. A force along the *minor* axis meets ``w a^2``.
    axis_rad
        Direction of the major axis from +x.
    weight_rad_per_nmm
        Rotational compliance ``w``.
    """

    centre_mm: tuple[float, float]
    major_mm: float
    minor_mm: float
    axis_rad: float
    weight_rad_per_nmm: float


@dataclass(frozen=True)
class Compliance:
    """A 3x3 planar compliance matrix and the point it is expressed at.

    ``matrix`` maps ``(fx [N], fy [N], m [N mm])`` applied at ``point_mm`` to
    ``(dx [mm], dy [mm], theta [rad])`` of that same point, in world axes.
    """

    matrix: FloatArray
    point_mm: tuple[float, float]

    @property
    def stiffness(self) -> FloatArray:
        """``K = C^-1``. Infinite entries cannot be represented, so a rigid direction raises."""
        return np.asarray(np.linalg.inv(self.matrix), dtype=float)

    def at(self, point_mm: Sequence[float]) -> Compliance:
        """Return the same physical suspension, loaded and observed at another point."""
        dx = float(point_mm[0]) - self.point_mm[0]
        dy = float(point_mm[1]) - self.point_mm[1]
        # Moving the observation point by d adds theta x d to its displacement.
        shift = np.array([[1.0, 0.0, -dy], [0.0, 1.0, dx], [0.0, 0.0, 1.0]])
        return Compliance(
            matrix=shift @ self.matrix @ shift.T, point_mm=(float(point_mm[0]), float(point_mm[1]))
        )

    def in_axes(self, angle_rad: float) -> FloatArray:
        """Return the matrix with its x axis turned to ``angle_rad`` from world +x."""
        turn = np.eye(3)
        turn[:2, :2] = rotation_matrix(-angle_rad)
        return np.asarray(turn @ self.matrix @ turn.T, dtype=float)

    def in_series_with(self, other: Compliance) -> Compliance:
        """Two suspensions end to end carry the same load, so compliances add."""
        return Compliance(self.matrix + other.at(self.point_mm).matrix, self.point_mm)

    def in_parallel_with(self, other: Compliance) -> Compliance:
        """Two suspensions side by side share the displacement, so stiffnesses add."""
        total = self.stiffness + other.at(self.point_mm).stiffness
        return Compliance(np.asarray(np.linalg.inv(total), dtype=float), self.point_mm)

    def ellipse(self) -> EllipseOfElasticity:
        """Centre of elasticity and principal second moments of the compliance."""
        w = float(self.matrix[2, 2])
        centre = (
            self.point_mm[0] - float(self.matrix[1, 2]) / w,
            self.point_mm[1] + float(self.matrix[0, 2]) / w,
        )
        block = self.at(centre).matrix[:2, :2] / w
        # block is [[<y^2>, -<xy>], [-<xy>, <x^2>]]; swap to second moments of position.
        moments = np.array([[block[1, 1], -block[0, 1]], [-block[0, 1], block[0, 0]]])
        values, vectors = np.linalg.eigh(moments)
        major = vectors[:, 1]
        angle = float(np.arctan2(major[1], major[0]))
        if angle <= -np.pi / 2.0 or angle > np.pi / 2.0:
            angle -= float(np.copysign(np.pi, angle))
        return EllipseOfElasticity(
            centre_mm=centre,
            major_mm=float(np.sqrt(max(values[1], 0.0))),
            minor_mm=float(np.sqrt(max(values[0], 0.0))),
            axis_rad=angle,
            weight_rad_per_nmm=w,
        )


def straight_beam(
    start_mm: Sequence[float],
    end_mm: Sequence[float],
    ei_nmm2: float,
    ea_n: float | None = None,
) -> Compliance:
    """Compliance of a uniform straight beam, expressed at its middle.

    ``diag(L/EA, L^3/(12 EI), L/EI)`` in axes along and across the beam. Pass
    ``ea_n=None`` for the inextensible idealisation.
    """
    start, end = np.asarray(start_mm, dtype=float), np.asarray(end_mm, dtype=float)
    along = end - start
    length = float(np.hypot(*along))
    if length <= 0.0 or ei_nmm2 <= 0.0:
        raise ValueError("the beam needs a positive length and bending rigidity")
    local = np.diag(
        [
            0.0 if ea_n is None else length / ea_n,
            length**3 / (12.0 * ei_nmm2),
            length / ei_nmm2,
        ]
    )
    turn = np.eye(3)
    turn[:2, :2] = rotation_matrix(float(np.arctan2(along[1], along[0])))
    middle = (start + end) / 2.0
    return Compliance(turn @ local @ turn.T, (float(middle[0]), float(middle[1])))


def flexure_compliance(geometry: FlexureGeometry, youngs_modulus_mpa: float) -> Compliance:
    """Compliance of one prismatic flexure lying along +x, expressed at its middle."""
    ei = youngs_modulus_mpa * geometry.width_mm * geometry.thickness_mm**3 / 12.0
    ea = youngs_modulus_mpa * geometry.width_mm * geometry.thickness_mm
    return straight_beam((0.0, 0.0), (geometry.length_mm, 0.0), ei, ea)


def circular_arc(
    centre_mm: Sequence[float],
    radius_mm: float,
    bisector_rad: float,
    half_angle_rad: float,
    ei_nmm2: float,
) -> Compliance:
    """Bending compliance of a uniform circular arc, at its centre of elasticity.

    Parameters
    ----------
    centre_mm, radius_mm
        Centre and radius of the arc.
    bisector_rad
        Direction from the centre to the middle of the arc.
    half_angle_rad
        ``gamma``: half the angle the arc subtends.
    """
    if radius_mm <= 0.0 or not 0.0 < half_angle_rad <= np.pi or ei_nmm2 <= 0.0:
        raise ValueError("the arc needs a positive radius, rigidity and half angle up to pi")
    gamma = half_angle_rad
    weight = 2.0 * gamma * radius_mm / ei_nmm2
    offset = radius_mm * np.sin(gamma) / gamma
    a2 = 0.5 * radius_mm**2 * (1.0 - np.sin(2.0 * gamma) / (2.0 * gamma))
    b2 = max(radius_mm**2 - offset**2 - a2, 0.0)
    # In axes with x along the bisector the beam spreads by a across it, b along it.
    local = np.diag([weight * a2, weight * b2, weight])
    turn = np.eye(3)
    turn[:2, :2] = rotation_matrix(bisector_rad)
    middle = np.asarray(centre_mm, dtype=float) + offset * np.array(
        [np.cos(bisector_rad), np.sin(bisector_rad)]
    )
    return Compliance(turn @ local @ turn.T, (float(middle[0]), float(middle[1])))


def numerical_compliance(
    model: Any, clamped_nodes: Sequence[int], loaded_node: int, point_mm: Sequence[float]
) -> Compliance:
    """Read the same matrix off the beam solver's tangent stiffness at rest.

    Independent of the closed forms above: it assembles the meshed structure, clamps
    ``clamped_nodes``, applies the three unit loads at ``loaded_node`` and moves the
    result to ``point_mm``.
    """
    _, tangent = model.internal_force_and_tangent(np.zeros(model.n_dof))
    held = {model.dof(n, c) for n in clamped_nodes for c in range(3)}
    free = [i for i in range(model.n_dof) if i not in held]
    loads = np.zeros((model.n_dof, 3))
    dofs = [model.dof(loaded_node, c) for c in range(3)]
    loads[dofs, [0, 1, 2]] = 1.0
    response = np.zeros((model.n_dof, 3))
    response[free] = np.linalg.solve(tangent[np.ix_(free, free)], loads[free])
    node = model.nodes[loaded_node]
    here = Compliance(response[dofs], (float(node[0]), float(node[1])))
    return here.at(point_mm)
