"""Two-dimensional co-rotational beam elements and a Newton-Raphson solver.

Why co-rotational
-----------------
A flexure in this project rotates a long way while the material inside it barely
strains at all. A linear beam element cannot express that: it confuses the large
rigid rotation with deformation and stiffens catastrophically.

The co-rotational formulation separates the two. Each element carries a local
frame that rotates with it, so the element's *rigid* motion is subtracted out and
what remains -- an axial stretch and two end rotations relative to the rotated
frame -- stays small enough for ordinary linear beam theory to describe exactly.
Large displacement, small strain. That is the regime a flexure lives in.

Formulation
-----------
Each node has three degrees of freedom: ``u``, ``v``, ``theta``. For an element
of undeformed length ``L0`` and current length ``Ln`` at current angle ``beta``:

* rigid rotation ``alpha = beta - beta0``,
* local deformations ``[Ln - L0, theta1 - alpha, theta2 - alpha]``,
* local forces from the linear beam relations
  ``N = EA/L0 * du``, ``M1 = EI/L0 * (4 t1 + 2 t2)``, ``M2 = EI/L0 * (2 t1 + 4 t2)``.

The local-to-global transformation ``B`` maps deformations to global degrees of
freedom, giving internal forces ``B^T f_local`` and a consistent tangent
``B^T k_local B`` plus the geometric terms from differentiating ``B`` itself.
Including those geometric terms is what makes Newton converge quadratically
rather than crawling.

Equilibrium is solved by Newton-Raphson with load stepping: the load (or the
prescribed rotation) is applied in increments, each one starting from the last
converged state, because a good initial guess is what keeps Newton in its basin.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

import numpy as np

from cmtool.core.units import FloatArray, IntArray, wrap_to_pi

#: Degrees of freedom per node: horizontal, vertical, rotation.
DOF_PER_NODE = 3


@dataclass(frozen=True)
class BeamSection:
    """Cross-section properties of one beam element.

    Attributes
    ----------
    area_mm2
        Cross-sectional area ``A``.
    second_moment_mm4
        In-plane second moment ``I``.
    youngs_modulus_mpa
        ``E``, in N/mm^2.
    """

    area_mm2: float
    second_moment_mm4: float
    youngs_modulus_mpa: float

    @classmethod
    def rectangular(
        cls, thickness_mm: float, width_mm: float, youngs_modulus_mpa: float
    ) -> BeamSection:
        """Build a section for a rectangle of in-plane ``t`` and out-of-plane ``w``."""
        return cls(
            area_mm2=thickness_mm * width_mm,
            second_moment_mm4=width_mm * thickness_mm**3 / 12.0,
            youngs_modulus_mpa=youngs_modulus_mpa,
        )

    @property
    def in_plane_thickness_mm(self) -> float:
        """In-plane depth ``t``, recovered as ``sqrt(12 I / A)``.

        Exact for a rectangle, since ``A = t w`` and ``I = w t^3 / 12`` give
        ``12 I / A = t^2``. Every section this solver builds is rectangular, and
        recovering ``t`` this way means the element carries its own thickness
        rather than the callers having to track it alongside.
        """
        return float(np.sqrt(12.0 * self.second_moment_mm4 / self.area_mm2))

    @property
    def ea(self) -> float:
        """Axial rigidity ``E A``."""
        return self.youngs_modulus_mpa * self.area_mm2

    @property
    def ei(self) -> float:
        """Bending rigidity ``E I``."""
        return self.youngs_modulus_mpa * self.second_moment_mm4


@dataclass
class BeamModel:
    """A planar frame of co-rotational beam elements.

    Attributes
    ----------
    nodes
        ``(n, 2)`` array of undeformed node coordinates, in mm.
    elements
        Pairs of node indices.
    sections
        One :class:`BeamSection` per element.
    """

    nodes: FloatArray
    elements: list[tuple[int, int]]
    sections: list[BeamSection]

    def __post_init__(self) -> None:
        self.nodes = np.asarray(self.nodes, dtype=float).reshape(-1, 2)
        if len(self.elements) != len(self.sections):
            raise ValueError("every element needs exactly one section")

    @property
    def n_nodes(self) -> int:
        """Number of nodes."""
        return int(self.nodes.shape[0])

    @property
    def n_dof(self) -> int:
        """Total number of degrees of freedom."""
        return self.n_nodes * DOF_PER_NODE

    def dof(self, node: int, component: int) -> int:
        """Global index of one degree of freedom (component 0=u, 1=v, 2=theta)."""
        return node * DOF_PER_NODE + component

    def deformed_nodes(self, displacement: FloatArray) -> FloatArray:
        """Node coordinates after applying a displacement vector."""
        offsets = np.asarray(displacement, dtype=float).reshape(-1, DOF_PER_NODE)[:, :2]
        return self.nodes + offsets

    def node_rotations(self, displacement: FloatArray) -> FloatArray:
        """Nodal rotations, in radians."""
        return np.asarray(displacement, dtype=float).reshape(-1, DOF_PER_NODE)[:, 2]

    # ------------------------------------------------------------- assembly

    @cached_property
    def _topology(self) -> _Topology:
        """Per-element arrays that do not change during a solve."""
        pairs = np.asarray(self.elements, dtype=int).reshape(-1, 2)
        ref = self.nodes[pairs[:, 1]] - self.nodes[pairs[:, 0]]
        length0 = np.hypot(ref[:, 0], ref[:, 1])
        if np.any(length0 <= 0.0):
            raise ValueError("beam element has zero length")
        dofs = np.concatenate(
            [
                pairs[:, [0]] * DOF_PER_NODE + np.arange(DOF_PER_NODE),
                pairs[:, [1]] * DOF_PER_NODE + np.arange(DOF_PER_NODE),
            ],
            axis=1,
        )
        ea = np.array([section.ea for section in self.sections])
        ei = np.array([section.ei for section in self.sections])
        k_local = np.zeros((len(pairs), 3, 3))
        k_local[:, 0, 0] = ea / length0
        k_local[:, 1, 1] = k_local[:, 2, 2] = 4.0 * ei / length0
        k_local[:, 1, 2] = k_local[:, 2, 1] = 2.0 * ei / length0
        return _Topology(
            pairs=pairs,
            dofs=dofs,
            length0=length0,
            beta0=np.arctan2(ref[:, 1], ref[:, 0]),
            k_local=k_local,
        )

    def _local_deformations(
        self, displacement: FloatArray
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Return ``(local, length, beta)`` for every element at once.

        ``local[:, 0]`` is the axial stretch and ``local[:, 1:]`` the two end
        rotations relative to the frame that rotates with the element.
        """
        topology = self._topology
        first, second = topology.pairs.T
        coords = self.deformed_nodes(displacement)
        rotations = self.node_rotations(displacement)
        current = coords[second] - coords[first]
        length = np.hypot(current[:, 0], current[:, 1])
        if np.any(length <= 0.0):
            raise ValueError("beam element has zero length")
        beta = np.arctan2(current[:, 1], current[:, 0])
        alpha = np.asarray(wrap_to_pi(beta - topology.beta0))
        local = np.stack(
            [
                length - topology.length0,
                np.asarray(wrap_to_pi(rotations[first] - alpha)),
                np.asarray(wrap_to_pi(rotations[second] - alpha)),
            ],
            axis=1,
        )
        return local, length, beta

    def internal_force_and_tangent(self, displacement: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Assemble the internal force vector and tangent stiffness matrix."""
        topology = self._topology
        local, length, beta = self._local_deformations(displacement)
        cos_b, sin_b, zero = np.cos(beta), np.sin(beta), np.zeros_like(beta)
        f_local = np.einsum("eij,ej->ei", topology.k_local, local)

        # Derivatives of the local deformations with respect to the global DOFs.
        r = np.stack([-cos_b, -sin_b, zero, cos_b, sin_b, zero], axis=1)
        o = np.stack([sin_b, -cos_b, zero, -sin_b, cos_b, zero], axis=1)
        z = o / length[:, None]
        b_matrix = np.stack([r, -z, -z], axis=1)
        b_matrix[:, 1, 2] += 1.0
        b_matrix[:, 2, 5] += 1.0

        element_force = np.einsum("eji,ej->ei", b_matrix, f_local)
        # Geometric stiffness: d(B)/d(d) contracted with the local forces. Without
        # these terms Newton still converges, but linearly instead of quadratically.
        outer_oo = np.einsum("ei,ej->eij", o, o)
        outer_ro = np.einsum("ei,ej->eij", r, o)
        element_tangent = (
            np.einsum("eji,ejk,ekl->eil", b_matrix, topology.k_local, b_matrix)
            + (f_local[:, 0] / length)[:, None, None] * outer_oo
            + ((f_local[:, 1] + f_local[:, 2]) / length**2)[:, None, None]
            * (outer_ro + outer_ro.transpose(0, 2, 1))
        )

        force = np.zeros(self.n_dof)
        tangent = np.zeros((self.n_dof, self.n_dof))
        np.add.at(force, topology.dofs, element_force)
        np.add.at(tangent, (topology.dofs[:, :, None], topology.dofs[:, None, :]), element_tangent)
        return force, tangent

    def roundoff_force(self) -> float:
        """Smallest out-of-balance force double precision can resolve on this mesh.

        An element's axial force is ``EA/L0`` times the difference of two nearly
        equal lengths, so coordinates of size ``x`` leave an error near
        ``eps * x * EA/L0`` however many Newton iterations are spent.
        """
        reach = float(np.max(np.abs(self.nodes))) if self.nodes.size else 0.0
        stiffest = float(np.max(self._topology.k_local[:, 0, 0]))
        return 64.0 * float(np.finfo(float).eps) * stiffest * reach

    def element_curvatures(self, displacement: FloatArray) -> FloatArray:
        """Peak curvature of each element, in 1/mm.

        Taken from the element's local end rotations, so it is the curvature the
        element's own bending energy corresponds to. Peak bending strain in a
        section of thickness ``t`` is ``t/2`` times this.
        """
        local, _, _ = self._local_deformations(displacement)
        length0 = self._topology.length0
        # Linear curvature field over the element; the larger magnitude of its ends.
        kappa1 = (-4.0 * local[:, 1] - 2.0 * local[:, 2]) / length0
        kappa2 = (2.0 * local[:, 1] + 4.0 * local[:, 2]) / length0
        return np.asarray(np.maximum(np.abs(kappa1), np.abs(kappa2)), dtype=float)


@dataclass(frozen=True)
class _Topology:
    """Element arrays fixed by the undeformed mesh."""

    pairs: IntArray
    dofs: IntArray
    length0: FloatArray
    beta0: FloatArray
    k_local: FloatArray


@dataclass
class SolveOutcome:
    """Result of a Newton-Raphson solve."""

    displacement: FloatArray
    reaction: FloatArray
    converged: bool
    iterations: list[int] = field(default_factory=list)
    residuals: list[float] = field(default_factory=list)
    steps: int = 0

    def summary(self) -> dict[str, Any]:
        """Return a JSON-serialisable summary."""
        return {
            "converged": self.converged,
            "steps": self.steps,
            "total_iterations": int(sum(self.iterations)),
            "max_iterations_in_a_step": max(self.iterations) if self.iterations else 0,
            "final_residual": self.residuals[-1] if self.residuals else None,
        }


class ConvergenceError(RuntimeError):
    """Raised when Newton-Raphson fails to converge within its iteration budget."""


def solve(
    model: BeamModel,
    *,
    fixed_dofs: dict[int, float] | None = None,
    prescribed_dofs: dict[int, float] | None = None,
    loads: dict[int, float] | None = None,
    steps: int = 10,
    max_iterations: int = 40,
    tolerance: float = 1e-9,
    initial: FloatArray | None = None,
) -> SolveOutcome:
    """Solve for equilibrium by Newton-Raphson with load stepping.

    Parameters
    ----------
    fixed_dofs
        Degrees of freedom held at a fixed value for the whole solve, as
        ``{dof_index: value}``. Usually zeros, for a clamped end.
    prescribed_dofs
        Degrees of freedom ramped from their current value to a target across the
        load steps. This is how a **prescribed input rotation** is applied.
    loads
        External forces and moments, ramped over the same steps.
    steps
        Number of load increments. More steps cost time but widen the basin of
        convergence; a flexure bent through a large angle needs several.
    tolerance
        Convergence test on the free-DOF residual norm, relative to the size of
        the forces in play: the applied load or the internal force, whichever is
        larger. Never tighter than double precision can resolve on this mesh.

    Returns
    -------
    SolveOutcome
        Includes the reaction vector, which is where the **input torque** comes
        from when the input rotation is prescribed.

    Raises
    ------
    ConvergenceError
        If any load step fails to converge.
    """
    fixed_dofs = dict(fixed_dofs or {})
    prescribed_dofs = dict(prescribed_dofs or {})
    loads = dict(loads or {})
    if set(fixed_dofs) & set(prescribed_dofs):
        raise ValueError("a degree of freedom cannot be both fixed and prescribed")
    if steps < 1:
        raise ValueError("steps must be at least 1")

    n_dof = model.n_dof
    displacement = np.zeros(n_dof) if initial is None else np.array(initial, dtype=float).copy()
    for index, value in fixed_dofs.items():
        displacement[index] = value

    constrained = sorted(set(fixed_dofs) | set(prescribed_dofs))
    free = np.array([i for i in range(n_dof) if i not in set(constrained)], dtype=int)

    start = {index: float(displacement[index]) for index in prescribed_dofs}
    external_full = np.zeros(n_dof)
    for index, value in loads.items():
        external_full[index] = value

    outcome = SolveOutcome(
        displacement=displacement, reaction=np.zeros(n_dof), converged=False, steps=steps
    )
    applied = float(np.linalg.norm(external_full))
    roundoff = model.roundoff_force()

    for step in range(1, steps + 1):
        fraction = step / steps
        for index, target in prescribed_dofs.items():
            displacement[index] = start[index] + fraction * (target - start[index])
        external = external_full * fraction

        converged = False
        for iteration in range(1, max_iterations + 1):
            internal, tangent = model.internal_force_and_tangent(displacement)
            residual = external - internal
            if free.size == 0:
                converged = True
                outcome.iterations.append(iteration)
                outcome.residuals.append(0.0)
                break

            size = float(np.linalg.norm(residual[free]))
            scale = max(applied, float(np.linalg.norm(internal)), 1e-300)
            norm = size / scale
            if norm < tolerance or size < roundoff:
                converged = True
                outcome.iterations.append(iteration)
                outcome.residuals.append(norm)
                break

            sub = tangent[np.ix_(free, free)]
            try:
                delta = np.linalg.solve(sub, residual[free])
            except np.linalg.LinAlgError as exc:
                raise ConvergenceError(
                    f"singular tangent stiffness at load step {step}/{steps}; the model is "
                    "under-constrained or has reached a limit point"
                ) from exc
            displacement[free] += delta

        if not converged:
            raise ConvergenceError(
                f"Newton-Raphson did not converge at load step {step}/{steps} "
                f"(residual {norm:.3e}, tolerance {tolerance:.1e}); try more steps"
            )

    internal, _ = model.internal_force_and_tangent(displacement)
    outcome.displacement = displacement
    outcome.reaction = internal - external_full
    outcome.converged = True
    return outcome
