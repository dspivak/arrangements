"""One cost, rod segments or frictionless masses; and pushing a swing (book Chapter 6, ``sec.modes``: ``ex.modes_chain``,
linked from its footnote "The companion code runs this one wiring with each matter at shrinking durations, and the
swing of ``ex.swing`` with a part that has a clock"; ``ex.swing`` and ``exc.swing_drag``).

For a reader of the book. The book's modes are solutions of a tangent arrangement; the library has no tangent
arrangements, so a solution is approached here by running an arrangement through the dynamics functor at shrinking
durations, and compared with the book's formula. ``chain(part, shape)`` is the closed system of ``ex.tangent_heat_chain``
with joints of conductance 1: three boxes in a row, each filled by ``part`` started at one entry of ``shape``, and two
``joint()`` couplers, each the cost ``1/2 (x_i - x_{i+1})^2``, so that the cost is ``1/2 x^T K x`` with ``K`` the
book's matrix, rows ``(1, -1, 0)``, ``(-1, 2, -1)``, ``(0, -1, 1)``. ``rod`` is a rod segment of heat capacity 1, ``mass`` a frictionless mass 1 at rest.
``run_chain(arr, total, n)`` takes ``n`` steps of duration ``total/n``. The shapes are the eigenvectors of ``K``:
``(1, 0, -1)`` with eigenvalue 1 and ``(1, -2, 1)`` with eigenvalue 3 (``SHAPES``).

The swing of ``ex.swing``, ``swing_with_a_push(x0, p0, m, kappa, gamma, rate, tau)``, is a frictionless mass ``m`` on a
spring ``kappa`` (with a drag ``gamma``, as in ``exc.swing_drag``, when ``gamma > 0``), a system that transfers out its
position ``x`` and receives a load, the push. The push comes from a part with a clock, ``clock``, whose state is the
elapsed time ``t`` and which pushes back ``cos(rate t)`` along the wire on which it hears the swing's position; the
label reads ``(ports . (clock || swing))``. ``positions(arr, n)`` runs it ``n`` steps and returns the swing's position
at each. Here ``m = 2`` and ``kappa = 3``, so the swing's own angular frequency is ``NU = sqrt(3/2)``.

Run from the library's folder with it on the path, as the README's *Run it* says (``PYTHONPATH=. .venv/bin/python example.py``):

    import jax
    jax.config.update("jax_enable_x64", True)
    import numpy as np
    from tests.test_modes import M, KAPPA, NU, chain, flat, mass, positions, rod, run_chain, swing_with_a_push
    print(flat(run_chain(chain(rod, [1.0, 0.0, -1.0]), 1.0, 800)))     # about e^{-1} (1, 0, -1): the shape shrinks
    s = flat(run_chain(chain(mass, [1.0, 0.0, -1.0]), np.pi, 1600))
    print(s[[0, 2, 4]])                                                 # about cos(pi) (1, 0, -1): the shape swings
    tau, n = 0.01, 4000                                                 # forty seconds, pushed at its own rate from rest
    x = positions(swing_with_a_push(0.0, 0.0, M, KAPPA, 0.0, NU, tau), n)
    print(abs(x[:n // 4]).max(), abs(x).max())       # higher and higher: 1.8 in ten seconds, 8.1 in forty,
                                                     # near 40 / (2 m nu) = 8.2

What the tests check, each of which could fail; in each the error against the book's formula halves when the duration
does, except the last, read at its settled amplitude. ``test_rods_keep_the_shape_and_decay``: three rod segments
started at a shape with eigenvalue ``mu`` keep the shape and shrink as ``e^{-mu t}``.
``test_masses_keep_the_same_shape_and_swing``: three frictionless masses on the same wiring keep it and swing as
``cos(sqrt(mu) t)``. ``test_masses_drift_together``: at the rate 0, the frictionless masses started at 0 with
momenta ``(1, 1, 1)`` drift together, ``x(t) = t (1, 1, 1)``, as ``ex.swing`` ends by saying.
``test_pushed_at_its_own_rate_it_goes_higher_and_higher``: pushed by ``cos(nu t)`` from rest, the swing follows
``t sin(nu t)/(2 m nu)``. ``test_pushed_at_the_wrong_rate_it_stays_low``: pushed at ``0.7 nu`` from the mode's state,
it follows the mode ``cos(0.7 nu t)/(kappa - m (0.7 nu)^2)``. ``test_drag_makes_the_gain_finite``: with a drag
``gamma = 0.4``, pushed at ``nu``, it settles to the amplitude ``1/(gamma nu)`` of ``exc.swing_drag``.

For agents: the heads before 2026-12-01 are in ``notes/P31-B-CH6-CH4-HISTORY-2026-12-01.md``.
"""

import jax
import jax.numpy as jnp
import numpy as np

from arrangements.arrangement import Arrangement, exact, zero_form
from arrangements.coalgebra import CotCoalgK, configuration, phase
from arrangements.functors import closed_step
from arrangements.hopfield import _tensor_balanced
from arrangements.interpretation import trivial_omega
from arrangements.pcK import PhiK
from arrangements.rvect import diagonal
from arrangements.wiring import boxes_and_couplers, compose_seq, trivial_parameter

Z = jnp.zeros(0)
IN = (Z, trivial_omega(0))
TRIV = lambda _o: (jnp.zeros(0), jnp.zeros(0))

SHAPES = {1.0: np.array([1.0, 0.0, -1.0]), 3.0: np.array([1.0, -2.0, 1.0])}


def flat(s):
    return np.concatenate([np.ravel(x) for x in jax.tree_util.tree_leaves(s)])


def joint():
    return Arrangement(
        P=trivial_parameter(), in_dim_M=0, out_dim_M=2, in_dim_N=0, out_dim_N=0,
        out_f=lambda q, m: Z, in_f=lambda q, m, n: Z,
        omega=exact(lambda q, m, n: -0.5 * (m[0] - m[1]) ** 2), label="joint",
    )


def rod(th0):
    return Arrangement(
        P=configuration(diagonal(jnp.array([1.0])), init=jnp.array([th0])),
        in_dim_M=0, out_dim_M=0, in_dim_N=0, out_dim_N=1,
        out_f=lambda q, m: q, in_f=lambda q, m, n: Z, omega=zero_form, label="rod",
    )


def mass(q0, p0=0.0):
    return Arrangement(
        P=phase(diagonal(jnp.array([1.0])), init=(jnp.array([q0]), jnp.array([p0]))),
        in_dim_M=0, out_dim_M=0, in_dim_N=0, out_dim_N=1,
        out_f=lambda q, m: q, in_f=lambda q, m, n: Z, omega=zero_form, label="mass",
    )


def chain(part, shape):
    """One wiring, one cost: three parts and two joints of stiffness 1."""
    return boxes_and_couplers([part(float(x)) for x in shape], [(0, 1), (1, 2)], [joint(), joint()])


def run_chain(arr, total, n):
    step = closed_step(arr, check=2, duration=total / n)
    s = arr.P.init
    for _ in range(n):
        s = step(s)
    return s


def test_rods_keep_the_shape_and_decay():
    total = 1.2
    for mu, shape in SHAPES.items():
        expected = np.exp(-mu * total) * shape
        errors = [np.linalg.norm(flat(run_chain(chain(rod, shape), total, n)) - expected) for n in (200, 400, 800)]
        assert errors[2] < 1e-2
        np.testing.assert_allclose(errors[0] / errors[1], 2.0, atol=0.1)
        np.testing.assert_allclose(errors[1] / errors[2], 2.0, atol=0.1)


def test_masses_keep_the_same_shape_and_swing():
    total = 1.2
    for mu, shape in SHAPES.items():
        expected = np.cos(np.sqrt(mu) * total) * shape
        errors = []
        for n in (200, 400, 800):
            arr = chain(mass, shape)
            s = run_chain(arr, total, n)
            q = flat(s)[[0, 2, 4]] if flat(s).size == 6 else flat(s)[:3]
            errors.append(np.linalg.norm(q - expected))
        assert errors[2] < 1e-2
        np.testing.assert_allclose(errors[0] / errors[1], 2.0, atol=0.25)
        np.testing.assert_allclose(errors[1] / errors[2], 2.0, atol=0.25)


def test_masses_drift_together():
    """``ex.swing``, its last sentence: at the rate 0 the frictionless masses of ``ex.modes_chain`` can drift together,
    ``x(t) = t (1, 1, 1)``; the joints are never stretched, so every duration gives it exactly."""
    arr = boxes_and_couplers([mass(0.0, 1.0) for _ in range(3)], [(0, 1), (1, 2)], [joint(), joint()])
    for total, n in ((1.2, 3), (1.2, 400), (5.0, 50)):
        s = flat(run_chain(arr, total, n))
        np.testing.assert_allclose(s[[0, 2, 4]], [total] * 3, atol=1e-12)
        np.testing.assert_allclose(s[[1, 3, 5]], [1.0] * 3, atol=1e-12)


def swing_with_a_push(x0, p0, m, kappa, gamma, rate, tau):
    """A mass on a spring, with drag ``gamma``, whose output port receives ``cos(rate t)`` from a part with a clock."""
    matter = CotCoalgK(Q_dim=1, init=jnp.array([x0, p0]), reads=(lambda s: s[:1] + tau * s[1:] / m,),
                       advances=(lambda s, xi: jnp.concatenate([s[:1] + tau * s[1:] / m,
                                                                s[1:] + tau * (xi - gamma * s[1:] / m)]),),
                       label="swing")
    swing = Arrangement(P=matter, in_dim_M=0, out_dim_M=0, in_dim_N=0, out_dim_N=1, out_f=lambda q, m_: q,
                        in_f=lambda q, m_, n: Z, omega=exact(lambda q, m_, n: -0.5 * kappa * q[0] ** 2), label="swing")
    clock_P = CotCoalgK(Q_dim=1, init=jnp.array([0.0]), reads=(lambda t: t + tau,), advances=(lambda t, xi: t + tau,),
                        label="clock")

    def clock_omega(q, m_, n):
        return (jnp.zeros(1), Z, jnp.cos(rate * q[0]) * jnp.ones(1))

    clock = Arrangement(P=clock_P, in_dim_M=0, out_dim_M=0, in_dim_N=1, out_dim_N=0, out_f=lambda q, m_: Z,
                        in_f=lambda q, m_, n: Z, omega=clock_omega, label="clock")
    wire = Arrangement(P=trivial_parameter(), in_dim_M=1, out_dim_M=1, in_dim_N=0, out_dim_N=0, out_f=lambda q, m_: Z,
                       in_f=lambda q, m_, n: m_, omega=zero_form, label="ports")
    arr = compose_seq(_tensor_balanced([clock, swing]), wire)
    assert arr.label == "(ports . (clock || swing))"
    return arr


def positions(arr, n):
    """The swing's position at each round: the state is (clock, position, momentum), flat."""
    O = PhiK(arr)
    f = jax.jit(lambda s: O.with_state(s).run_one(IN, TRIV)[1])
    s = O.state
    out = []
    for _ in range(n + 1):
        out.append(np.concatenate([np.ravel(np.asarray(x, float)) for x in jax.tree_util.tree_leaves(s)
                                   if np.asarray(x).size])[1])
        s = f(s)
    return np.array(out)


M, KAPPA = 2.0, 3.0
NU = float(np.sqrt(KAPPA / M))


def test_pushed_at_its_own_rate_it_goes_higher_and_higher():
    total = 40.0
    errors = []
    for n in (4000, 8000, 16000):
        tau = total / n
        x = positions(swing_with_a_push(0.0, 0.0, M, KAPPA, 0.0, NU, tau), n)
        t = np.arange(n + 1) * tau
        errors.append(np.abs(x - t * np.sin(NU * t) / (2 * M * NU)).max())
    assert errors[2] < 0.1
    np.testing.assert_allclose(errors[0] / errors[1], 2.0, atol=0.2)
    np.testing.assert_allclose(errors[1] / errors[2], 2.0, atol=0.2)
    # the amplitude keeps rising: the largest swing in each of two windows, against tau / (2 m nu)
    t = np.arange(16001) * (total / 16000)
    assert np.abs(x[t > 30]).max() > 2.5 * np.abs(x[t < 15]).max()
    np.testing.assert_allclose(np.abs(x).max(), total / (2 * M * NU), rtol=0.03)


def test_pushed_at_the_wrong_rate_it_stays_low():
    rate = 0.7 * NU
    gain = 1.0 / (KAPPA - M * rate**2)
    total = 40.0
    errors = []
    for n in (4000, 8000, 16000):
        tau = total / n
        x = positions(swing_with_a_push(gain, 0.0, M, KAPPA, 0.0, rate, tau), n)
        t = np.arange(n + 1) * tau
        errors.append(np.abs(x - gain * np.cos(rate * t)).max())
    assert errors[2] < 0.05
    np.testing.assert_allclose(errors[0] / errors[1], 2.0, atol=0.3)
    np.testing.assert_allclose(errors[1] / errors[2], 2.0, atol=0.3)
    assert np.abs(x).max() < 1.1 * gain < 40.0 / (2 * M * NU)


def test_drag_makes_the_gain_finite():
    gamma = 0.4
    total, n = 200.0, 40000
    tau = total / n
    x = positions(swing_with_a_push(0.0, 0.0, M, KAPPA, gamma, NU, tau), n)
    t = np.arange(n + 1) * tau
    np.testing.assert_allclose(np.abs(x[t > 170]).max(), 1.0 / (gamma * NU), rtol=0.01)
