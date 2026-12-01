"""Four examples of the book's Chapter 4 run on R^n (book plan P97 (b), *Every example runs*; Claude Opus 5.5, session
2b921594, 2026-12-01).

* Ch 4 ``ex.kernel_theories``: the heat kernel ``H(tau)`` of the two-segment rod, a Markov kernel (rows sum to one,
  ``H(0) = I``, ``H(s) H(t) = H(s + t)``), beside the rod of Ch 2 ``sec.heat`` with two segments (heat capacity one
  each, one joint of conductance ``1/4``) built as an arrangement (``book_chain``) and stepped by ``Phi``. Finding: one
  step of the rod at duration ``tau`` is ``I + tau A`` (``A`` the joint's flows), which multiplies the temperature
  difference by ``1 - tau/2``, not ``e^{-tau/2}``; ``H(tau)`` is the limit of ``n`` steps at ``tau/n``, the error
  falling like ``1/n``. So ``H(tau)`` is the flow of the rod's differential equation (Ch 5 ``ex.tangent_heat``), not
  the rod's step at duration ``tau``.
* Ch 4 ``ex.avoiding_walls``: travelers in ``P = R^2`` with a bump ``sigma_m`` of radius ``r`` as personal space; the
  wall ``W : R -> R^2``, ``t |-> (0, t)``, a proper map, with ``lambda_N`` the length measure on ``R``, discretized as
  point masses ``h`` at a grid ``t_j`` (so ``W_* lambda_N`` is the point masses ``h`` at ``(0, t_j)``). The wiring of
  ``eqn.radon_wall_wiring`` is built box for box: the traveler, the dot, the ``sigma`` box (a map box sending ``m`` to
  the samples ``sigma_m(p_j)`` at the measure's points), the ``wall`` box reading out the weights, and the closed
  ``-d ev`` box with cost ``ev(f, w) = sum_j w_j f_j``; and the two travelers of ``eqn.traveler_overlap_wiring`` with
  the closed ``-dC`` box, ``C`` the overlap integral by a grid quadrature of Lebesgue measure. Run by ``Phi``.
* Ch 4 ``ex.compact_support`` and ``ex.radon_measures``: these are functors, not arrangements; checked here as
  ordinary calculations at a small instance on ``R`` and ``R^2``: each functor law (unit and a two-map composite) and
  each monoidal law the examples state.
"""
import jax
import jax.numpy as jnp
import numpy as np

from arrangements.arrangement import Arrangement, exact, zero_form
from arrangements.coalgebra import configuration
from arrangements.functors import Phi
from arrangements.interpretation import trivial_omega
from arrangements.network import fan_box, map_box
from arrangements.rvect import diagonal
from arrangements.wiring import compose_seq, tensor_arrangements, trivial_parameter

from tests.chain import IN_POS, book_chain, flat_state, one_port_box, state_like

NO_LOAD = lambda _o: (jnp.zeros(0), jnp.zeros(0))


def _step(arr, state, tau):
    """One step of ``Phi(arr)`` at duration ``tau``, for a closed arrangement."""
    _, _, s = Phi(arr).with_state(state).run_one(IN_POS, NO_LOAD, tau)
    return s


# ---------------------------------------------------------------------------
# ex.kernel_theories: the heat kernel and the two-segment rod.
# ---------------------------------------------------------------------------


def two_speaker_kernel(q1, q2):
    """``eqn.two_speaker_kernel``: listener ``j`` hears the first speaker in proportion ``q_j``."""
    return np.array([[q1, 1 - q1], [q2, 1 - q2]])


def test_kernel_theories_two_speaker_kernel_is_markov():
    """``ex.kernel_theories``: ``M(q)`` is row-stochastic at every configuration of a grid in ``(0,1)^2``, and at
    ``q = (1/2, 1/4)`` it is the network of ``ex.load_two_speakers`` (``eqn.loads_by_weight``)."""
    grid = [0.01, 0.25, 0.5, 0.75, 0.99]
    for q1 in grid:
        for q2 in grid:
            M = two_speaker_kernel(q1, q2)
            assert (M >= 0).all()
            np.testing.assert_allclose(M.sum(axis=1), 1.0, atol=1e-15)
    np.testing.assert_allclose(two_speaker_kernel(0.5, 0.25), [[0.5, 0.5], [0.25, 0.75]], atol=1e-15)


def heat_kernel(tau):
    """The heat kernel of ``ex.kernel_theories``: it keeps the mean of the two temperatures and multiplies their
    difference by ``e^{-tau/2}``, the solution of the closed rod's differential equation (Ch 6
    ``sec.closed_system_ode``)."""
    e = np.exp(-tau / 2)
    return 0.5 * np.array([[1 + e, 1 - e], [1 - e, 1 + e]])


def two_segment_rod(thetas):
    """Ch 2 ``sec.heat`` with two segments: heat capacity one each, one joint of conductance ``1/4``."""
    segments = [one_port_box(configuration, 1.0, jnp.array([t]), "segment") for t in thetas]
    return book_chain(segments, [0.25])


def rod_run(thetas, tau, n):
    """``n`` steps of ``Phi`` of the rod at duration ``tau / n`` each, from ``thetas``; the temperatures at the end."""
    arr = two_segment_rod(thetas)
    s = arr.P.init
    for _ in range(n):
        s = _step(arr, s, tau / n)
    return np.asarray(flat_state(s))


def test_kernel_theories_heat_kernel_is_markov():
    """``ex.kernel_theories``: ``H(tau)`` has nonnegative entries and rows summing to one on a grid of durations,
    ``H(0) = I``, and ``H(s) H(t) = H(s + t)``."""
    grid = [0.0, 0.1, 0.25, 1.0, 3.0, 10.0]
    for t in grid:
        H = heat_kernel(t)
        assert (H >= 0).all()
        np.testing.assert_allclose(H.sum(axis=1), 1.0, atol=1e-15)
    np.testing.assert_allclose(heat_kernel(0.0), np.eye(2), atol=1e-15)
    for s in grid:
        for t in grid:
            np.testing.assert_allclose(heat_kernel(s) @ heat_kernel(t), heat_kernel(s + t), atol=1e-14)
    # its eigenvectors: the mean kept, the difference multiplied by e^{-tau/2}
    for t in grid:
        np.testing.assert_allclose(heat_kernel(t) @ [1, 1], [1, 1], atol=1e-15)
        np.testing.assert_allclose(heat_kernel(t) @ [1, -1], np.exp(-t / 2) * np.array([1, -1]), atol=1e-15)


def test_kernel_theories_rod_step_and_its_limit():
    """``ex.kernel_theories`` against the rod of ``sec.heat`` run by ``Phi``. One step at duration ``tau`` is
    ``I + tau A``, ``A = (1/4) [[-1, 1], [1, -1]]``: the difference is multiplied by ``1 - tau/2``, which is not
    ``H(tau)``; ``n`` steps at ``tau / n`` approach ``H(tau)``, the error about ``1/n`` times a constant."""
    A = 0.25 * np.array([[-1.0, 1.0], [1.0, -1.0]])
    for theta in ([8.0, 0.0], [1.0, 3.0]):
        theta = np.array(theta)
        for tau in (0.25, 1.0):
            one = rod_run(theta, tau, 1)
            np.testing.assert_allclose(one, (np.eye(2) + tau * A) @ theta, atol=1e-12)
            np.testing.assert_allclose(one[0] - one[1], (1 - tau / 2) * (theta[0] - theta[1]), atol=1e-12)
            np.testing.assert_allclose(one.sum(), theta.sum(), atol=1e-12)
            assert abs(one - heat_kernel(tau) @ theta).max() > 1e-4      # one step is not H(tau)
            errs = [abs(rod_run(theta, tau, n) - heat_kernel(tau) @ theta).max() for n in (1, 10, 100)]
            print(f"theta0={theta}, tau={tau}: |rod(n steps of tau/n) - H(tau) theta| at n=1,10,100: {errs}")
            assert errs[0] > errs[1] > errs[2]
            np.testing.assert_allclose(errs[1] / errs[2], 10.0, rtol=0.05)  # first order in tau/n


# ---------------------------------------------------------------------------
# ex.avoiding_walls: travelers, a wall, and two travelers, in P = R^2.
# ---------------------------------------------------------------------------

R = 1.0      # radius of a traveler's personal space
ETA = 1.0    # a traveler's response


def bump(m, pts):
    """``sigma_m`` at the points ``pts`` (shape ``(J, 2)``): ``exp(-1/s)``, ``s = 1 - |x - m|^2 / R^2``, zero where
    ``s <= 0``; smooth, nonnegative, zero outside the disc of radius ``R`` about ``m``."""
    s = 1.0 - jnp.sum((pts - m) ** 2, axis=1) / R ** 2
    inside = s > 0
    return jnp.where(inside, jnp.exp(-1.0 / jnp.where(inside, s, 1.0)), 0.0)


H_WALL = 0.01
T_WALL = np.arange(-2.0, 2.0 + H_WALL / 2, H_WALL)        # covers every support met below
WALL_POINTS = jnp.stack([jnp.zeros_like(T_WALL), T_WALL], axis=1)   # W(t_j) = (0, t_j)
WALL_WEIGHTS = jnp.full(T_WALL.shape, H_WALL)               # W_* lambda_N, discretized: mass h at each W(t_j)
J = T_WALL.shape[0]


def traveler(m0, label="traveler"):
    """A traveler ``<0|0> -> <0|R^2>``: a configuration integrator on ``R^2`` reading out its place ``m``."""
    return Arrangement(
        P=configuration(diagonal(jnp.array([ETA, ETA])), init=jnp.asarray(m0, dtype=float)),
        in_dim_M=0, out_dim_M=0, in_dim_N=0, out_dim_N=2,
        out_f=lambda q, m: q, in_f=lambda q, m, n: jnp.zeros(0), omega=zero_form,
        label=label,
    )


def ev_box():
    """The closed ``-d ev`` box ``<0|R^J> (x) <0|R^J> -> I``: ``ev(f, w) = sum_j w_j f_j``, the integral of a function
    sampled at the measure's points against the measure's weights."""
    return Arrangement(
        P=trivial_parameter(), in_dim_M=0, out_dim_M=2 * J, in_dim_N=0, out_dim_N=0,
        out_f=lambda q, e: jnp.zeros(0), in_f=lambda q, e, n: jnp.zeros(0),
        omega=exact(lambda q, e, n: -jnp.sum(e[:J] * e[J:])),
        label="-d ev",
    )


def wall_arrangement(m0):
    """``eqn.radon_wall_wiring``: traveler and wall side by side; the dot copies ``m`` to the outer port and to
    ``sigma``; ``sigma_m`` and ``W_* lambda_N`` meet in the ``-d ev`` box. Outer interface ``<0|R^2>``."""
    parts = tensor_arrangements([traveler(m0), map_box(lambda v: WALL_WEIGHTS, 0, J, "wall")])   # m, w
    dot = fan_box(2 + J, [0, 1, 0, 1] + list(range(2, 2 + J)), "dot")                           # m, m, w
    sig = tensor_arrangements([fan_box(2, [0, 1], "id"), map_box(lambda m: bump(m, WALL_POINTS), 2, J, "sigma"),
                               fan_box(J, range(J), "id")])                                     # m, sigma_m, w
    meet = tensor_arrangements([fan_box(2, [0, 1], "id"), ev_box()])                            # m
    return compose_seq(compose_seq(compose_seq(parts, dot), sig), meet)


def wall_cost(m):
    """``C_W(m) = int sigma_m d(W_* lambda_N)``, beside the arrangement, to check it."""
    return jnp.sum(WALL_WEIGHTS * bump(m, WALL_POINTS))


def _outer_step(arr, s, tau, out_dim):
    """One step of ``Phi(arr)`` for an arrangement ``I -> <0|R^out_dim>``, nothing arriving at its outer port."""
    out, _, s1 = Phi(arr).with_state(s).run_one(IN_POS, lambda _o: (jnp.zeros(out_dim), jnp.zeros(0)), tau)
    return np.asarray(out[0]), s1


def test_avoiding_walls_wall_pushes_traveler_off():
    """``ex.avoiding_walls``, the wall. Run by ``Phi``: the step at durations 1/4 and 1 is ``m - tau ETA dC_W|_m``
    (the load ``-dC_W|_m`` comes back to the traveler; the wall, fixed, has no state and nothing moves it); the outer
    port reads ``m``. Run on from ``(0.3, 0.2)`` at durations 1/4 and 1: the traveler's distance from the wall grows
    at every step while its personal space meets the wall, ``C_W`` never rises and falls under a thousandth of its
    start in 40 steps; at duration 1 it steps clear of the wall, ``C_W = 0`` and ``x >= R``, where no load reaches it and
    it rests; at duration 1/4 it creeps toward ``x = R``, where the bump flattens out; from ``(-0.3, 0.2)`` it goes the other way; at ``(0, 0.2)``,
    on the wall, the load across it is zero (an unstable rest, by symmetry)."""
    for m0 in ([0.3, 0.2], [-0.5, 1.4]):
        arr = wall_arrangement(m0)
        for tau in (0.25, 1.0):
            out, s1 = _outer_step(arr, arr.P.init, tau, 2)
            np.testing.assert_allclose(out, m0, atol=1e-14)
            m1 = np.asarray(flat_state(s1))
            np.testing.assert_allclose(m1, np.asarray(m0) - tau * ETA * np.asarray(jax.grad(wall_cost)(jnp.asarray(m0))),
                                       atol=1e-12)
    for sign in (1.0, -1.0):
        arr = wall_arrangement([sign * 0.3, 0.2])
        for tau in (0.25, 1.0):
            s, xs, costs = arr.P.init, [], []
            for _ in range(40):
                m = np.asarray(flat_state(s))
                xs.append(m[0]), costs.append(float(wall_cost(jnp.asarray(m))))
                _, s = _outer_step(arr, s, tau, 2)
            xs = sign * np.array(xs)
            moving = np.array(costs[:-1]) > 0
            assert (np.diff(xs)[moving] > 0).all() and (np.diff(xs)[~moving] == 0).all()
            assert (np.diff(costs) <= 0).all()
            assert costs[-1] < 1e-3 * costs[0] and xs[-1] > 0.9 * R
            if tau == 1.0:
                assert costs[-1] == 0.0 and xs[-1] >= R      # stepped clear of the wall, and then at rest
            print(f"wall, start x = {sign * 0.3}, tau = {tau}: x {xs[:6] * sign} ..., C_W {np.round(costs[:6], 4)} ...; "
                  f"after 40 steps x = {xs[-1] * sign:.4f}, C_W = {costs[-1]:.3g}")
    on = np.asarray(jax.grad(wall_cost)(jnp.array([0.0, 0.2])))
    assert abs(on[0]) < 1e-14


GRID_H = 0.05
_g = np.arange(-3.0, 3.0 + GRID_H / 2, GRID_H)
GRID = jnp.asarray(np.stack(np.meshgrid(_g, _g, indexing="ij"), axis=-1).reshape(-1, 2))   # lambda_P, discretized


def overlap(m):
    """``eqn.traveler_overlap_cost``, ``C(m) = int sigma_{m_1} sigma_{m_2} d lambda_P``, by the grid quadrature."""
    return GRID_H ** 2 * jnp.sum(bump(m[:2], GRID) * bump(m[2:], GRID))


def two_travelers(m1, m2):
    """``eqn.traveler_overlap_wiring``: two travelers, the dots copying ``(m_1, m_2)`` to the outer ports and to the
    closed ``-dC`` box. Outer interface ``<0|R^2 x R^2>``."""
    parts = tensor_arrangements([traveler(m1, "traveler 1"), traveler(m2, "traveler 2")])
    dots = fan_box(4, [0, 1, 2, 3, 0, 1, 2, 3], "dots")
    cost = Arrangement(
        P=trivial_parameter(), in_dim_M=0, out_dim_M=4, in_dim_N=0, out_dim_N=0,
        out_f=lambda q, e: jnp.zeros(0), in_f=lambda q, e, n: jnp.zeros(0),
        omega=exact(lambda q, e, n: -overlap(e)), label="-dC",
    )
    return compose_seq(compose_seq(parts, dots), tensor_arrangements([fan_box(4, range(4), "id"), cost]))


def test_avoiding_walls_two_travelers_separate():
    """``ex.avoiding_walls``, two travelers. ``C`` counts each pair once: ``C(m_1, m_2) = C(m_2, m_1)``. Run by
    ``Phi``: traveler ``i``'s step at durations 1/4 and 1 is ``m_i - tau ETA d_i C|_m``; run on from centres ``0.6``
    apart, the distance grows at every step, ``C`` falls to under a thousandth of its start, and the midpoint stays
    put (the loads are opposite, ``d_1 C = -d_2 C``, up to the quadrature)."""
    m1, m2 = np.array([0.0, 0.1]), np.array([0.6, -0.1])
    m = jnp.asarray(np.concatenate([m1, m2]))
    np.testing.assert_allclose(float(overlap(m)), float(overlap(jnp.concatenate([m[2:], m[:2]]))), rtol=1e-12)
    arr = two_travelers(m1, m2)
    for tau in (0.25, 1.0):
        out, s1 = _outer_step(arr, arr.P.init, tau, 4)
        np.testing.assert_allclose(out, m, atol=1e-14)
        np.testing.assert_allclose(np.asarray(flat_state(s1)), np.asarray(m - tau * ETA * jax.grad(overlap)(m)), atol=1e-12)
    g = np.asarray(jax.grad(overlap)(m))
    np.testing.assert_allclose(g[:2], -g[2:], atol=1e-6 * abs(g).max())
    s, dists, costs = arr.P.init, [], []
    for _ in range(400):
        mm = np.asarray(flat_state(s))
        dists.append(np.linalg.norm(mm[:2] - mm[2:])), costs.append(float(overlap(jnp.asarray(mm))))
        _, s = _outer_step(arr, s, 1.0, 4)
    mm = np.asarray(flat_state(s))
    assert (np.diff(dists) > 0).all() and (np.diff(costs) < 0).all()
    assert costs[-1] < 1e-3 * costs[0]
    np.testing.assert_allclose((mm[:2] + mm[2:]) / 2, (m1 + m2) / 2, atol=1e-4)
    print(f"two travelers: distance {dists[0]:.3f} -> {dists[-1]:.3f}, C {costs[0]:.4g} -> {costs[-1]:.4g}, "
          f"midpoint {(mm[:2] + mm[2:]) / 2}")


# ---------------------------------------------------------------------------
# ex.compact_support and ex.radon_measures: two functors on proper maps, at a small instance. Not arrangements: these
# are ordinary calculations, each law on a unit (the identity) and on a two-map composite.
# ---------------------------------------------------------------------------

def bump1(c, r):
    """A bump on ``R`` about ``c`` of radius ``r``, compactly supported in ``[c - r, c + r]``."""
    def f(x):
        x = np.asarray(x, dtype=float)
        s = 1.0 - ((x - c) / r) ** 2
        return np.where(s > 0, np.exp(-1.0 / np.where(s > 0, s, 1.0)), 0.0)
    return f


H1 = lambda x: 2.0 * np.asarray(x) + 1.0          # proper: affine, nonconstant
H2 = lambda x: -0.5 * np.asarray(x) + 3.0         # proper
ID = lambda x: np.asarray(x)
XS = np.linspace(-10.0, 10.0, 4001)               # where functions on R are compared
F, G = bump1(0.5, 1.0), bump1(-1.0, 2.0)


def pull(h, f):
    """``h^* f = f . h``."""
    return lambda x: f(h(x))


def test_compact_support_functor_and_monoidal_laws():
    """``ex.compact_support`` on ``R`` and ``R^2``. Functor: ``id^* f = f``; ``(H2 . H1)^* f = H1^* (H2^* f)``; each
    pullback along a proper map is compactly supported, ``H^* f`` zero off ``H^{-1}([c - r, c + r])``; and the
    footnote's ``x``-axis ``R -> R^2`` pulls a bump on ``R^2`` back to one on ``R``. Coproducts: a function on
    ``R + R`` is a pair, and ``(H1 + H2)^* (f, g) = (H1^* f, H2^* g)``; the codiagonal pulls ``f`` back to
    ``(f, f)``. Product: ``(f * g)(x, y) = f(x) g(y)`` is compactly supported on ``R x R``, natural,
    ``(H1 x H2)^* (f * g) = H1^* f * H2^* g``, with unit the constant ``1`` on ``R^0`` (``f * 1 = f``) and
    associative. Module: sums and products by smooth functions stay compactly supported."""
    np.testing.assert_array_equal(pull(ID, F)(XS), F(XS))
    np.testing.assert_array_equal(pull(lambda x: H2(H1(x)), F)(XS), pull(H1, pull(H2, F))(XS))
    for h, inv in ((H1, lambda y: (y - 1.0) / 2.0), (H2, lambda y: (y - 3.0) / -0.5)):
        a, b = sorted([inv(0.5 - 1.0), inv(0.5 + 1.0)])
        hf = pull(h, F)(XS)
        assert (hf[(XS < a) | (XS > b)] == 0).all() and (hf[(XS > a) & (XS < b)] > 0).all()
    axis = lambda x: np.stack([np.asarray(x), np.zeros_like(x)], axis=-1)
    bump2 = lambda p: np.where(np.sum((p - [0.3, 0.4]) ** 2, -1) < 1,
                               np.exp(-1 / np.maximum(1 - np.sum((p - [0.3, 0.4]) ** 2, -1), 1e-300)), 0.0)
    on_axis = bump2(axis(XS))
    assert (on_axis[np.abs(XS - 0.3) >= np.sqrt(1 - 0.16)] == 0).all() and on_axis.max() > 0
    # coproducts: a function on R + R is a pair (f on the first copy, g on the second)
    pair = (F, G)
    plus = (pull(H1, pair[0]), pull(H2, pair[1]))          # (H1 + H2)^* (f, g), copy by copy
    np.testing.assert_array_equal(plus[0](XS), F(H1(XS)))
    np.testing.assert_array_equal(plus[1](XS), G(H2(XS)))
    codiag = (pull(ID, F), pull(ID, F))                    # nabla : R + R -> R, proper
    np.testing.assert_array_equal(codiag[0](XS), F(XS))
    np.testing.assert_array_equal(codiag[1](XS), F(XS))
    # (H2 + H2) . (H1 + H1) = (H2 H1) + (H2 H1): the pair pulls back copy by copy, composite equal
    np.testing.assert_array_equal(pull(H1, pull(H2, G))(XS), pull(lambda x: H2(H1(x)), G)(XS))
    # products
    star = lambda f, g: (lambda x, y: f(x) * g(y))
    X, Y = np.meshgrid(XS[::40], XS[::40], indexing="ij")
    fg = star(F, G)(X, Y)
    assert (fg[(np.abs(X - 0.5) >= 1) | (np.abs(Y + 1) >= 2)] == 0).all()
    np.testing.assert_array_equal(star(F, G)(H1(X), H2(Y)), star(pull(H1, F), pull(H2, G))(X, Y))
    np.testing.assert_array_equal(star(F, G)(ID(X), ID(Y)), fg)
    np.testing.assert_array_equal(star(pull(H1, pull(H2, F)), pull(H1, pull(H2, G)))(X, Y),
                                  star(F, G)(H2(H1(X)), H2(H1(Y))))
    one = lambda pt: 1.0                                    # the unit: the function 1 on R^0
    np.testing.assert_array_equal(star(F, one)(XS, None), F(XS))
    K = bump1(2.0, 0.5)
    Z = np.full_like(X, 2.1)
    left = lambda x, y, z: star(F, G)(x, y) * K(z)          # (f * g) * k
    right = lambda x, y, z: F(x) * star(G, K)(y, z)         # f * (g * k)
    np.testing.assert_allclose(left(X, Y, Z), right(X, Y, Z), rtol=1e-15)
    # module over smooth functions, and the order
    phi = lambda x: np.cos(x) + x ** 3
    s = F(XS) + G(XS)
    assert (s[(XS < -3) | (XS > 1.5)] == 0).all()
    assert (phi(XS) * F(XS))[(XS <= -0.5) | (XS >= 1.5)].max() == 0 and (F(XS) - F(XS) == 0).all()
    assert (np.minimum(F(XS), F(XS)) <= F(XS)).all()


class Measure:
    """A Radon measure given by finitely many point masses: ``mu(f) = sum_k w_k f(p_k)``, ``w_k >= 0``. Lebesgue
    measure is discretized as a grid of point masses (``lebesgue``), honest on functions supported inside the grid."""

    def __init__(self, points, weights):
        self.p, self.w = np.asarray(points, dtype=float), np.asarray(weights, dtype=float)
        assert (self.w >= 0).all()

    def __call__(self, f):
        return float(np.sum(self.w * f(self.p)))

    def push(self, h):
        """``h_* mu``, ``(h_* mu)(g) = mu(g . h)``: the masses moved to ``h(p_k)``."""
        return Measure(h(self.p), self.w)

    def __matmul__(self, other):
        """The product measure ``mu (x) nu``: masses ``w_k v_l`` at ``(p_k, q_l)``, on functions of two arguments."""
        P, Q = np.meshgrid(np.arange(len(self.w)), np.arange(len(other.w)), indexing="ij")
        return Measure2(self.p[P.ravel()], other.p[Q.ravel()], (self.w[P] * other.w[Q]).ravel())


class Measure2(Measure):
    def __init__(self, p1, p2, w):
        self.p1, self.p2, self.w = p1, p2, np.asarray(w, dtype=float)

    def __call__(self, f):
        return float(np.sum(self.w * f(self.p1, self.p2)))


def lebesgue(a, b, h):
    """Length measure on ``[a, b]`` by the midpoint rule, masses ``h`` at the cell midpoints."""
    pts = np.arange(a + h / 2, b, h)
    return Measure(pts, np.full(pts.shape, h))


def test_radon_measures_functor_and_monoidal_laws():
    """``ex.radon_measures`` on ``R``, ``R^0`` and ``R^2``. Each measure is a linear map on compactly supported
    functions sending nonnegative ones to nonnegative numbers (checked on ``0``, a sum, and ``f >= 0``). Pushforward
    ``(h_* mu)(g) = mu(g . h)``: by the identity, ``mu``; along ``H2 . H1``, ``H2_* H1_* mu``, on a point mass and on
    length measure; the length measure pushed by ``H1`` is ``1/2`` of length measure (change of variables). The
    point mass at the origin and the length measure along the ``x``-axis are pushforwards (from ``R^0`` and from
    ``R``). Coproducts: a measure on ``R + R`` is a pair, ``(mu, nu)(f, g) = mu(f) + nu(g)``, natural in
    ``H1 + H2``. Product: ``(mu (x) nu)(f * g) = mu(f) nu(g)``; natural, ``(H1 x H2)_*(mu (x) nu) = H1_* mu (x) H2_*
    nu`` on a test function that is not a product; unit the unit mass on ``R^0``; associative. Module: sums and
    scaling by a nonnegative smooth function."""
    lam = lebesgue(-12.0, 12.0, 1e-3)
    dirac = Measure([0.25], [1.0])
    mixed = Measure([-1.3, 0.2, 0.9], [0.5, 2.0, 1.0])
    for mu in (lam, dirac, mixed):
        assert mu(lambda x: 0.0 * x) == 0.0
        np.testing.assert_allclose(mu(lambda x: F(x) + G(x)), mu(F) + mu(G), rtol=1e-12)
        assert mu(F) >= 0 and mu(G) >= 0
        for g in (F, G):
            np.testing.assert_allclose(mu.push(ID)(g), mu(g), rtol=1e-14)
            np.testing.assert_allclose(mu.push(lambda x: H2(H1(x)))(g), mu.push(H1).push(H2)(g), rtol=1e-12)
            np.testing.assert_allclose(mu.push(H1)(g), mu(pull(H1, g)), rtol=1e-14)
    np.testing.assert_allclose(lam.push(H1)(G), 0.5 * lam(G), rtol=1e-6)
    # the point mass at the origin and the length measure along the x-axis, as pushforwards
    unit = Measure(np.zeros((1, 0)), [1.0])                                 # unit mass on R^0
    origin = unit.push(lambda p: np.zeros((len(p), 2)))
    def b2(p):                                                              # a bump on R^2, radius 2 about (0.1, 0)
        s = 1.0 - np.sum((np.asarray(p) - [0.1, 0.0]) ** 2, -1) / 4.0
        return np.where(s > 0, np.exp(-1.0 / np.where(s > 0, s, 1.0)), 0.0)
    np.testing.assert_allclose(origin(b2), np.exp(-1.0 / (1.0 - 0.01 / 4.0)), rtol=1e-15)
    along = lam.push(lambda x: np.stack([x, np.zeros_like(x)], -1))
    np.testing.assert_allclose(along(b2), 2 * 0.4439938161680794, rtol=1e-6)   # 2 int_{-1}^{1} e^{-1/(1-u^2)} du
    # coproducts
    pair_eval = lambda mu, nu, f, g: mu(f) + nu(g)
    np.testing.assert_allclose(pair_eval(mixed.push(H1), dirac.push(H2), F, G), mixed(pull(H1, F)) + dirac(pull(H2, G)))
    np.testing.assert_allclose(pair_eval(mixed, dirac, F, G), mixed(F) + dirac(G))
    # products
    mu, nu = mixed, lebesgue(-6.0, 6.0, 1e-2)
    prod = mu @ nu
    np.testing.assert_allclose(prod(lambda x, y: F(x) * G(y)), mu(F) * nu(G), rtol=1e-12)
    joint = lambda x, y: np.exp(-(x - y) ** 2) * G(y)                       # not a product of two functions
    np.testing.assert_allclose((mu.push(H1) @ nu.push(H2))(joint), prod(lambda x, y: joint(H1(x), H2(y))), rtol=1e-12)
    np.testing.assert_allclose((mu.push(ID) @ nu.push(ID))(joint), prod(joint), rtol=1e-14)
    comp = lambda x: H2(H1(x))
    np.testing.assert_allclose((mu.push(H1).push(H2) @ nu.push(H1).push(H2))(joint),
                               prod(lambda x, y: joint(comp(x), comp(y))), rtol=1e-12)
    with_unit = mu @ unit
    np.testing.assert_allclose(with_unit(lambda x, z: F(x)), mu(F), rtol=1e-15)
    k = Measure([0.0, 1.0], [0.3, 0.7])
    lhs = sum(wa * wb * wc * F(a) * G(b) * F(c) for a, wa in zip(mu.p, mu.w) for b, wb in zip(dirac.p, dirac.w)
              for c, wc in zip(k.p, k.w))
    np.testing.assert_allclose(lhs, (mu @ dirac)(lambda x, y: F(x) * G(y)) * k(F), rtol=1e-12)
    np.testing.assert_allclose(lhs, mu(F) * (dirac @ k)(lambda y, z: G(y) * F(z)), rtol=1e-12)
    # module over nonnegative smooth functions
    phi = lambda x: 1.0 + np.asarray(x) ** 2
    scaled = Measure(mixed.p, mixed.w * phi(mixed.p))
    np.testing.assert_allclose(scaled(F), mixed(lambda x: phi(x) * F(x)), rtol=1e-14)
    summed = Measure(np.concatenate([mixed.p, dirac.p]), np.concatenate([mixed.w, dirac.w]))
    np.testing.assert_allclose(summed(G), mixed(G) + dirac(G), rtol=1e-14)
