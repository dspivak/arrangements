"""The same predictor, wired two ways: the model gives way to the world, or the world to the model (book Chapter 4,
``sec.predictor_active``: the paragraph "So the same predictor, with the same wrong model ...", linked from its
footnote "The companion code builds both arrangements, without the affect and with the share held at 1, and runs them
at several durations"; the two wirings of ``eqn.predictive_coding_wiring``).

For a reader of the book. The library's parts are in ``arrangements/predictor.py``. ``free_mass(m, q0, p0)`` is the
physical system ``sys``: a frictionless mass ``m`` with no cost of its own, reading out its position. ``predictor(f, o,
G, eta, mu0, theta0, dy)`` is the modeling predictor of ``def.model_predictor``: its state is the book's estimate ``x``,
``mu`` in the code (starting at ``mu0``), and a model parameter ``theta`` (starting at ``theta0``); its forecast is ``f(theta, tau, x)``; it hears a
value ``y`` and sends out its prediction ``o(xhat)``; its response function is ``G``, its learning rate ``eta``. It has
no share input and no affect output: the share is held at 1, so its pushback on the value it hears is
``o(xhat) - y``. ``sensor(g, k, dx, dy, y0)`` is the follower of ``ex.follower``, whose report ``y`` moves toward
``g(q_sys)`` by ``k tau (g(q_sys) - y)`` each step (``k = 1`` here), load-free and unilateral, so no load reaches
``sys``. ``one_way(sys, sensor, pred)`` is the first wiring, predictive coding; ``active(sys, pred, g)`` is the second,
the sensor removed and ``g`` drawn as a node in the wiring's in-transfer, so the predictor's load comes back to ``sys``
as ``(T g)^T (o(xhat) - g(q_sys))``, ``eqn.active_load``. Both transfer out the prediction. ``run(arr, tau, steps)``
runs either through the dynamics functor, each step told the duration ``tau``. In this file, ``pair(kind, ...)``
builds the paragraph's pair; ``mass_of`` and ``theta_of`` read the mass's ``(q, p)`` and the model's ``theta`` off a
state.

The paragraph's numbers: a frictionless mass 1 at rest at position 1; the model ``f(theta, tau, x) = e^{-theta tau} x``
on ``X = Y = R``, ``o`` and ``g`` the identity, ``theta`` starting at 1; the share held at 1. Run from the library's folder
with it on the path, as the README's *Run it* says (``PYTHONPATH=. .venv/bin/python example.py``):

    import jax
    jax.config.update("jax_enable_x64", True)
    from arrangements.predictor import run
    from tests.test_predictor import mass_of, pair, theta_of
    for kind in ("one_way", "active"):
        arr = pair(kind, eta=1.0)                     # learning on, learning rate 1
        s = run(arr, 0.1, 600)                        # sixty seconds, at the duration 0.1
        print(kind, arr.label)
        print("  mass at", float(mass_of(kind, s)[0][0]), " theta", float(theta_of(kind, s)))
    # one_way: the mass stays at 1, and theta goes to 0: the model learns that the position does not decay.
    # active: the mass is pulled to 0, and theta stays above 1/2: the world gives way to the model.

What the tests check, each of which could fail. ``test_predictor_sends_its_prediction`` and
``test_grouping_transfers_out_the_prediction``: the predictor, and each wiring, send out ``o(xhat)``.
``test_force_on_system_is_the_prediction_error_pulled_back`` and ``test_force_with_two_observation_maps``: one step of
the second wiring changes the mass's momentum by ``tau (T g)^T (o(xhat) - g(q))``, with ``o`` and ``g`` the same map or
two different ones. ``test_one_way_leaves_the_system_alone``: through the sensor the mass coasts exactly as it would
alone. ``test_active_pulls_the_system_to_the_prediction``: with the model held fixed, the second wiring pulls the mass
to 0 and the first leaves it at 1. ``test_duration_zero_is_the_identity``. ``test_learning_one_way_learns_the_world_active_moves_it``:
the paragraph's two extremes, at durations 0.1 and 0.05.

For agents: the heads before 2026-12-01 are in ``notes/P31-B-CH6-CH4-HISTORY-2026-12-01.md``; book plan P84 (g),
Claude Opus 5.5, 4eacd80b.
"""

import jax
import jax.numpy as jnp
import pytest

from arrangements.functors import Phi
from arrangements.predictor import _IN, active, free_mass, one_way, predictor, run, sensor


def decay(theta, tau, mu):          # f(theta, tau, mu) = e^{-theta tau} mu, f(theta, 0, mu) = mu
    return jnp.exp(-theta[0] * tau) * mu


ident = lambda x: x


def pair(kind, *, o=ident, g=None, q0=1.0, p0=0.0, mu0=1.0, eta=0.0):
    """The predictor observes by ``o``; the system is observed by ``g``, the predictor's ``o`` unless given."""
    g = o if g is None else g
    sys = free_mass(1.0, q0, p0)
    pred = predictor(decay, o, jnp.eye(1), eta, mu0, 1.0, dy=1)
    if kind == "active":
        return active(sys, pred, g)
    return one_way(sys, sensor(g, 1.0, 1, 1, y0=[q0]), pred)


def mass_of(kind, s):               # (q, p) of the mass
    return s[0][0] if kind == "active" else s[0][0][0]


def theta_of(kind, s):
    return (s[0][1] if kind == "active" else s[0][1])[1][0]


def test_predictor_sends_its_prediction():
    """The modeling predictor sends out its prediction o(xhat) at its forecast xhat (book def.model_predictor)."""
    pred = predictor(decay, jnp.sin, jnp.eye(1), 0.0, 0.4, 1.0, dy=1)
    xhat = pred.P.look_ahead(pred.P.init, 0.1)
    assert jnp.allclose(xhat, jnp.exp(-0.1) * 0.4)
    out = pred.out_f(xhat, jnp.zeros(0))
    assert out.shape == (1,) and jnp.allclose(out, jnp.array([jnp.sin(xhat[0])]))


@pytest.mark.parametrize("kind", ["one_way", "active"])
def test_grouping_transfers_out_the_prediction(kind):
    """Both arrangements transfer out the predictor's prediction o(xhat), a value in Y."""
    arr, tau = pair(kind, o=jnp.sin, mu0=0.4), 0.1
    assert arr.out_dim_N == 1
    tell = lambda _o: (jnp.zeros(arr.out_dim_N), jnp.zeros(arr.in_dim_N))
    out_pos = Phi(arr).with_state(arr.P.init).run_one(_IN, tell, tau)[0]
    xhat = jnp.exp(-tau) * 0.4
    assert jnp.allclose(jnp.ravel(jax.tree_util.tree_leaves(out_pos)[0]), jnp.array([jnp.sin(xhat)]), atol=1e-6)


def test_force_on_system_is_the_prediction_error_pulled_back():
    """One active step: the mass's momentum gains tau (T_x o)^T (o(xhat) - o(x))."""
    o = jnp.sin
    q0, p0, mu0, tau = 0.7, 0.3, 0.2, 0.1
    s = run(pair("active", o=o, q0=q0, p0=p0, mu0=mu0), tau, 1)
    x = q0 + tau * p0                       # the mass's look-ahead
    xhat = jnp.exp(-tau) * mu0              # the predictor's forecast
    force = jnp.cos(x) * (jnp.sin(xhat) - jnp.sin(x))
    assert jnp.allclose(mass_of("active", s)[1][0], p0 + tau * force, atol=1e-6)


def test_force_with_two_observation_maps():
    """The system observed by its own g, the predictor by its o (book sec.predictor_active, eqn.active_load):
    one active step gives the mass's momentum tau (T_q g)^T (o(xhat) - g(q))."""
    o, g = jnp.sin, lambda q: 2.0 * q + q ** 3
    q0, p0, mu0, tau = 0.7, 0.3, 0.2, 0.1
    s = run(pair("active", o=o, g=g, q0=q0, p0=p0, mu0=mu0), tau, 1)
    q = q0 + tau * p0                       # the mass's look-ahead
    xhat = jnp.exp(-tau) * mu0              # the predictor's forecast
    force = (2.0 + 3.0 * q ** 2) * (jnp.sin(xhat) - g(q))
    assert jnp.allclose(mass_of("active", s)[1][0], p0 + tau * force, atol=1e-6)


@pytest.mark.parametrize("tau", [0.1, 0.05])
def test_one_way_leaves_the_system_alone(tau):
    """Through the sensor the mass coasts exactly as it would alone."""
    n = int(round(6.0 / tau))
    q, p = mass_of("one_way", run(pair("one_way", p0=0.2), tau, n))
    assert jnp.allclose(p[0], 0.2) and jnp.allclose(q[0], 1.0 + n * tau * 0.2, atol=1e-5)


@pytest.mark.parametrize("tau", [0.1, 0.05])
def test_active_pulls_the_system_to_the_prediction(tau):
    """With the sensor removed the mass is pulled to where the model says it goes; through the sensor it stays."""
    n = int(round(60.0 / tau))
    q_active = mass_of("active", run(pair("active"), tau, n))[0][0]
    q_one_way = mass_of("one_way", run(pair("one_way"), tau, n))[0][0]
    assert abs(q_active) < 1e-2 and jnp.allclose(q_one_way, 1.0)


def test_duration_zero_is_the_identity():
    arr = pair("active", p0=0.3, mu0=0.4)
    s = run(arr, 0.0, 5)
    assert jnp.allclose(mass_of("active", s)[0], mass_of("active", arr.P.init)[0])
    assert jnp.allclose(s[0][1][0], arr.P.init[0][1][0])


@pytest.mark.parametrize("tau", [0.1, 0.05])
def test_learning_one_way_learns_the_world_active_moves_it(tau):
    """With learning on, the one-way model's decay rate goes to 0 (the mass does not decay); the active model keeps a
    decay, having pulled the mass to 0 to fit it."""
    n = int(round(60.0 / tau))
    s_one_way, s_active = run(pair("one_way", eta=1.0), tau, n), run(pair("active", eta=1.0), tau, n)
    assert abs(theta_of("one_way", s_one_way)) < 1e-3 and theta_of("active", s_active) > 0.5
    assert jnp.allclose(mass_of("one_way", s_one_way)[0][0], 1.0) and abs(mass_of("active", s_active)[0][0]) < 1e-2
