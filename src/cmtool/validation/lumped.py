"""A mechanism whose flexures are each one 3x3 compliance, joined by rigid links.

This re-creates the *displaced compliance matrix* idea of Sorgona, Cirelli, Giannini
and Verotti (2024), doi:10.1007/s11044-024-10014-4, from its description: every
flexure keeps the constant, diagonal compliance matrix of its undeformed shape, but
that matrix rides on the link it is attached to, so large rotations of the links are
followed exactly while each flexure itself stays linear. It exists only so that the
percentages in that paper can be re-derived here; the toolkit's own solvers do not
use it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from cmtool.core.units import FloatArray, rotation_matrix
from cmtool.flexures.compliance import Compliance

#: Rotation by +90 degrees: the derivative of a rotation matrix is ``QUARTER @ R``.
QUARTER = np.array([[0.0, -1.0], [1.0, 0.0]])


@dataclass(frozen=True)
class LumpedFlexure:
    """One flexure between two bodies. Body 0 is the ground."""

    first: int
    second: int
    compliance: Compliance


def solve_lumped(
    flexures: Sequence[LumpedFlexure],
    n_bodies: int,
    loaded_body: int,
    point_mm: Sequence[float],
    load: Sequence[float],
    steps: int = 20,
) -> tuple[FloatArray, float]:
    """Return the displacement of ``point_mm`` and the rotation of ``loaded_body``.

    ``load`` is ``(fx, fy, m)`` with the force fixed in direction and applied at the
    point as it moves. Solved as zero total force on every free body, ramping the load.
    """
    from scipy.optimize import root

    point = np.asarray(point_mm, dtype=float)
    full = np.asarray(load, dtype=float)
    stiffness = [f.compliance.stiffness for f in flexures]
    centres = [np.asarray(f.compliance.point_mm, dtype=float) for f in flexures]
    size = max(float(np.max(np.abs(full))), 1e-30)

    def out_of_balance(free: FloatArray, applied: FloatArray) -> FloatArray:
        pose = np.zeros((n_bodies, 3))
        pose[1:] = free.reshape(-1, 3)
        gradient = np.zeros_like(pose)
        for flexure, k, centre in zip(flexures, stiffness, centres, strict=True):
            i, j = flexure.first, flexure.second
            arm_i = rotation_matrix(pose[i, 2]) @ centre
            arm_j = rotation_matrix(pose[j, 2]) @ centre
            gap = (pose[j, :2] + arm_j) - (pose[i, :2] + arm_i)
            local = rotation_matrix(-pose[i, 2]) @ gap
            reaction = k @ np.array([local[0], local[1], pose[j, 2] - pose[i, 2]])
            force = rotation_matrix(pose[i, 2]) @ reaction[:2]
            gradient[j, :2] += force
            gradient[i, :2] -= force
            gradient[j, 2] += force @ (QUARTER @ arm_j) + reaction[2]
            gradient[i, 2] -= (
                force @ (QUARTER @ arm_i) + reaction[2] + reaction[:2] @ (QUARTER @ local)
            )
        arm = rotation_matrix(pose[loaded_body, 2]) @ point
        gradient[loaded_body, :2] -= applied[:2]
        gradient[loaded_body, 2] -= applied[2] + applied[:2] @ (QUARTER @ arm)
        return np.asarray(gradient[1:].ravel() / size, dtype=float)

    state = np.zeros(3 * (n_bodies - 1))
    reached, increment = 0.0, 1.0 / steps
    while reached < 1.0:
        target = min(1.0, reached + increment)
        found = root(out_of_balance, state, args=(full * target,), tol=1e-12)
        settled = float(np.max(np.abs(found.fun))) < 1e-7
        # A large change over a small load step means the root finder has jumped to a
        # different equilibrium rather than followed this one.
        if settled and float(np.max(np.abs(found.x - state)[2::3])) < 0.35:
            state, reached = found.x, target
            continue
        increment /= 2.0
        if increment < 1.0 / 4096.0:
            raise RuntimeError(f"the lumped model lost equilibrium at {100.0 * reached:.0f}% load")
    x, y, turn = state.reshape(-1, 3)[loaded_body - 1]
    moved = np.array([x, y]) + rotation_matrix(turn) @ point - point
    return np.asarray(moved, dtype=float), float(turn)
