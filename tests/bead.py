"""The bead as the book draws it (Ch 3 ``ex.bead``, ``eqn.bead_wd``): a frictionless mass and a spring, nested.

``mass_box(P)`` is the box ``mass : 1 -> <1|R>`` filled by the integrator ``P`` (a frictionless mass: state
``(q, p)``, reading out its look-ahead ``y = q + tau p/m``); it has no inclination field of its own.
``spring_box(kappa)`` is ``spring : 1 -> <R^2|1>``, no state, inclination field
``(kappa (x' - x), kappa (x - x'))`` at its two inputs ``(x, x')``, minus the differential of ``kappa/2 (x - x')^2``.
``bead(P, kappa)`` nests them in the bead's wiring: the mass's output ``y`` goes out at the bead's output and, through
the dot, to the spring's first input; the bead's input ``x`` goes to the spring's second. So it is a system
``1 -> <R|R>`` whose label reads ``(bead_wiring . (mass || spring(kappa)))``.

``flat_bead(P, kappa)`` is the same system written as one box, its inclination field the spring's put on the mass's
position and the bead's input; ``tests/test_rest_output_sign.py`` checks that the two step alike.
"""

import jax.numpy as jnp

from arrangements.arrangement import Arrangement, exact, zero_form
from arrangements.wiring import compose_seq, parallel_arrangements, trivial_parameter

Z = jnp.zeros(0)


def mass_box(P, label="mass"):
    """``mass : 1 -> <1|R>``: the box the frictionless mass ``P`` fills, reading out its position."""
    return Arrangement(P=P, in_dim_M=0, out_dim_M=0, in_dim_N=0, out_dim_N=1,
                       out_f=lambda q, m_: q, in_f=lambda q, m_, n: Z, omega=zero_form, label=label)


def spring_box(kappa):
    """``spring : 1 -> <R^2|1>``: no state; at its inputs ``(x, x')`` it pushes back
    ``(kappa (x' - x), kappa (x - x'))``."""
    return Arrangement(P=trivial_parameter(), in_dim_M=0, out_dim_M=0, in_dim_N=2, out_dim_N=0,
                       out_f=lambda q, m_: Z, in_f=lambda q, m_, n: Z,
                       omega=exact(lambda q, m_, n: -0.5 * kappa * (n[0] - n[1]) ** 2),
                       label=f"spring({kappa:g})")


def bead_wiring():
    """The wiring of ``eqn.bead_wd``, ``<R^2|R> -> <R|R>``: the mass's ``y`` to the output and to the spring's first
    input, the bead's input ``x`` to the spring's second."""
    return Arrangement(P=trivial_parameter(), in_dim_M=2, out_dim_M=1, in_dim_N=1, out_dim_N=1,
                       out_f=lambda q, m_: m_, in_f=lambda q, m_, n: jnp.concatenate([m_, n]),
                       omega=lambda q, m_, n: (Z, jnp.zeros(1), jnp.zeros(1)), label="bead_wiring")


def bead(P, kappa):
    """The bead of ``ex.bead``: ``mass_box(P)`` and ``spring_box(kappa)`` nested in ``bead_wiring()``."""
    return compose_seq(parallel_arrangements(mass_box(P), spring_box(kappa)), bead_wiring())


def flat_bead(P, kappa, label="bead"):
    """The same system as one box: input ``x``, output ``y``, inclination field ``-d(kappa/2 (x - y)^2)``."""
    return Arrangement(P=P, in_dim_M=0, out_dim_M=0, in_dim_N=1, out_dim_N=1,
                       out_f=lambda q, m_: q, in_f=lambda q, m_, n: Z,
                       omega=exact(lambda q, m_, n: -0.5 * kappa * jnp.sum((n - q) ** 2)), label=label)
