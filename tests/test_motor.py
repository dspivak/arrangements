"""The motor of ``arrangements.motor`` against the sheet that draws it (book plan P119 (a)).

The sheet is the book repo's ``notes/runs/motor-explained-b8318ae8/winding-motor.tex``,
``fig:assembly`` and ``fig:drive``. What runs in IMC here: the motor is
``compose_seq(wheel (x) winding, wires)`` and the drive the battery and motors filled into a
second wiring; every field is read off a composite's own ``omega``, every step is
``functors.open_step``, which checks itself against ``Phi``. The energy sums and the steady
speed are ordinary calculations beside those runs, and say so.
"""
import jax
import jax.numpy as jnp
import numpy as np

from arrangements import feeding_parts as fp
from arrangements import motor as mo
from arrangements.functors import open_step

jax.config.update("jax_enable_x64", True)
EMPTY = jnp.zeros(0)
RNG = np.random.default_rng(0)
KT, IND, RES, MASS, DRAG = 1.5, 0.5, 0.4, 0.7, 2.0


def the_motor(**kw):
    p = dict(mass=MASS, kt=KT, inductance=IND, resistance=RES, drag=DRAG)
    p.update(kw)
    return mo.motor(**p)


def field(arr, q, n):
    xi_q, _, xi_n = arr.omega(jnp.asarray(q, float), EMPTY, jnp.asarray(n, float))
    return np.asarray(xi_q), np.asarray(xi_n)


def rates(arr, state, n, torque=None):
    """The composite's own rates at ``state``: one Euler step of duration 1 (``h = 1``) less the state.
    Euler is linear in the duration, so this is the vector field, read off ``open_step``."""
    step = open_step(arr, n, torque, check=0, duration=1.0)
    flat = lambda s: np.concatenate([np.ravel(x) for x in jax.tree_util.tree_leaves(s)])
    return flat(step(state)) - flat(state)


def test_interface_and_parts():
    m = the_motor()
    assert (m.in_dim_M, m.out_dim_M, m.in_dim_N, m.out_dim_N) == (0, 0, 2, 1)
    assert m.P.Q_dim == 2
    assert "motor wheel" in m.label and "motor winding" in m.label


def test_readout_is_the_angle():
    m = the_motor()
    for th, phi in RNG.normal(size=(5, 2)):
        np.testing.assert_allclose(m.out_f(jnp.array([th, phi]), EMPTY), [th])


def test_field_is_the_sheets():
    """kt i dtheta + (d V - R i) dphi - d i dV + 0 dd, at random points, duty in [-1, 1]."""
    m = the_motor()
    for th, phi, V in RNG.normal(size=(8, 3)):
        d = RNG.uniform(-1, 1)
        i = (phi - KT * th) / IND
        xq, xn = field(m, [th, phi], [V, d])
        np.testing.assert_allclose(xq, [KT * i, d * V - RES * i], atol=1e-12)
        np.testing.assert_allclose(xn, [-d * i, 0.0], atol=1e-12)


def test_update_is_the_sheets_with_an_outside_torque():
    """One step from ((theta, p), phi), told (V, d) and the outside torque at the shaft: the
    sheet's update (theta, p, phi) + tau (p/mass, kt i + extq - drag p/mass, d V - R i)."""
    tau = 0.01
    for th, p, phi, V, ext in RNG.normal(size=(5, 5)):
        d = RNG.uniform(-1, 1)
        m = the_motor(angle=th, momentum=p, flux=phi)
        s = open_step(m, [V, d], [ext], duration=tau)(m.P.init)
        i = (phi - KT * th) / IND
        want = [th + tau * p / MASS, p + tau * (KT * i + ext - DRAG * p / MASS), phi + tau * (d * V - RES * i)]
        got = np.concatenate([np.ravel(x) for x in jax.tree_util.tree_leaves(s)])
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)


def test_power_balance():
    """Along the motor's own rates, the stored energy (phi - kt theta)^2/2L + p^2/2mass rises by the
    supply's power, V times minus the load on V (= d V i), less R i^2 and drag w^2, plus the outside
    torque times the speed. An identity at every point, so checked at random points."""
    energy = lambda th, p, phi: (phi - KT * th) ** 2 / (2 * IND) + p ** 2 / (2 * MASS)
    for th, p, phi, V, ext in RNG.normal(size=(8, 5)):
        d = RNG.uniform(-1, 1)
        m = the_motor(angle=th, momentum=p, flux=phi)
        r = rates(m, m.P.init, [V, d], [ext])
        rise = np.dot(jax.grad(lambda z: energy(*z))(jnp.array([th, p, phi])), r)
        _, xn = field(m, [th, phi], [V, d])
        i, w = (phi - KT * th) / IND, p / MASS
        supplied = -V * xn[0]
        np.testing.assert_allclose(supplied, d * V * i, atol=1e-12)
        np.testing.assert_allclose(rise, supplied - RES * i ** 2 - DRAG * w ** 2 + ext * w, atol=1e-10)


def test_zero_drag_is_the_books_frictionless_motor():
    """Ch 6 ex.motor: a capacitor C on the winding, R = drag = 0, duty 1. Its rates are the book's
    s' = -i, phi' = s/C, theta' = p/J, p' = K i, with s = C times the capacitor's voltage."""
    C, J = 0.3, MASS
    for v, th, p, phi in RNG.normal(size=(5, 4)):
        cap = fp.rod_segment(C, v, "capacitor")
        m = the_motor(resistance=0.0, drag=0.0, angle=th, momentum=p, flux=phi)
        closed = fp.send(mo.drive(cap, m), {0: 1.0}, "duty 1")
        state = closed.P.init
        r = rates(closed, state, [], [0.0])
        i = (phi - KT * th) / IND
        np.testing.assert_allclose(r, [-i / C, p / J, KT * i, v], atol=1e-12)


def test_drive_is_the_flat_wiring():
    """Plugging the battery into the motor gives the same readout and field as the battery,
    wheel and winding filled into one wiring (the sheet's nesting check)."""
    bat = mo.battery(5.0, 1.0, 100.0)
    m = the_motor()
    nested = mo.drive(bat, m)
    flat = fp.fill([bat, mo.wheel(MASS, DRAG), mo.winding(KT, IND, RES)],
                   fp.transfer("flat", 3, 2, 1, 1, lambda o, n: jnp.stack([o[0], n[0], o[1]]), lambda o: o[1:2]))
    for V, th, phi in RNG.normal(size=(5, 3)):
        d = RNG.uniform(-1, 1)
        q = jnp.array([abs(V) + 1, th, phi])
        np.testing.assert_allclose(nested.out_f(q, EMPTY), flat.out_f(q, EMPTY))
        for a, b in zip(nested.omega(q, EMPTY, jnp.array([d])), flat.omega(q, EMPTY, jnp.array([d]))):
            np.testing.assert_allclose(a, b, atol=1e-12)


def test_two_motors_on_one_battery_add_their_currents():
    bat = mo.battery(5.0, 1.0, 100.0)
    both = mo.drive(bat, [the_motor(label="left"), the_motor(label="right")])
    assert (both.in_dim_N, both.out_dim_N) == (2, 2)
    q = jnp.array([5.0, 2.0, 7.0, -1.0, 3.0])
    i1, i2 = (7.0 - KT * 2.0) / IND, (3.0 + KT) / IND
    for d1, d2 in [(-1.0, 0.5), (0.0, 0.0), (0.8, 1.0)]:
        xq, _ = field(both, q, [d1, d2])
        np.testing.assert_allclose(both.out_f(q, EMPTY), [2.0, -1.0])
        np.testing.assert_allclose(xq[0], -d1 * i1 - d2 * i2, atol=1e-12)


def test_steady_speed_under_a_constant_load():
    """Duty d on a full battery V, constant outside torque P: the speed settles at
    w = (kt d V + R P) / (kt^2 + R drag), the current at (drag w - P) / kt (ordinary algebra
    beside the run). The run is the drive with the duty sent in, told P at the shaft, stepped
    by open_step (Euler, whose rest point is the equation's)."""
    V, d, P, tau = 2.0, 0.8, -0.5, 0.01
    closed = fp.send(mo.drive(mo.battery(V, 1.0, 1e6), the_motor()), {0: d})
    step = open_step(closed, [], [P], duration=tau)
    s = closed.P.init
    for _ in range(10000):
        s = step(s)
    flat = lambda s: np.concatenate([np.ravel(x) for x in jax.tree_util.tree_leaves(s)])
    th0 = flat(s)
    for _ in range(100):
        s = step(s)
    x = flat(s)
    w = (KT * d * V + RES * P) / (KT ** 2 + RES * DRAG)
    np.testing.assert_allclose(x[2] / MASS, w, rtol=1e-6)
    np.testing.assert_allclose((x[3] - KT * x[1]) / IND, (DRAG * w - P) / KT, rtol=1e-6)
    np.testing.assert_allclose((x[1] - th0[1]) / (100 * tau), w, rtol=1e-6)
