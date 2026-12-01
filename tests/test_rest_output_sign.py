"""Beads at rest, and springs in series at rest (book Chapter 6, ``sec.arrangements_at_rest``: ``ex.bead_rest``, linked
from its footnote "The companion code runs a bead and the two beads to these data", and ``ex.springs_rest``).

For a reader of the book. The *bead* of Ch 3 ``ex.bead`` (``eqn.bead_wd``) is a frictionless mass and a spring nested
in one wiring; here it is ``bead(m, k, y0)``, built as drawn by ``tests/bead.py``: the box ``mass`` filled by a
frictionless mass of mass ``m`` at position ``y0`` and at rest, the box ``spring(k)`` with spring constant ``k`` (the
book's ``kappa``), and the wiring that sends the mass's position ``y`` to the bead's output and to the spring, and the
bead's input ``x`` to the spring's other end. Its label reads ``(bead_wiring . (mass || spring(k)))``. Its cost
function is ``k/2 (x - y)^2``; ``pushback(arr, q, x)`` is what it pushes back through its input, ``k (y - x)``. A step
of the dynamics functor told the input value ``x`` and the load ``lambda`` received at the output is ``open_step``, and
``fixed(arr, x, lambda, duration)`` asks whether that step leaves the state where it is: whether the bead is *at
rest* there (``def.rest_relation``). ``two_beads(P1, P2, k1, k2)`` wires the first bead's output to the second's input,
as in ``eqn.two_beads_at_rest``: the values on the three wires are ``x``, ``y`` and ``z``, and the combined system's
port data are ``(x, z, -lambda, lambda)``.

The paragraph has no numbers of its own; these are spring constants 1 and 3 with free ends at 0 and 1, so the middle
mass rests at ``y = 3/4`` and all three wires carry the load ``3/4``. Run from the library's folder with it on the
path, as the README's *Run it* says (``PYTHONPATH=. .venv/bin/python example.py``):

    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from arrangements.coalgebra import phase
    from arrangements.functors import open_step
    from arrangements.rvect import diagonal
    from tests.bead import bead
    from tests.test_rest_output_sign import two_beads
    at_rest = lambda y: phase(diagonal(jnp.array([1.0])), init=(jnp.array([y]), jnp.array([0.0])))  # mass 1 at y
    b = bead(at_rest(4.0), 2.0)                       # spring constant 2, position y = 4
    print(b.label)                                    # (bead_wiring . (mass || spring(2)))
    print(b.omega(jnp.array([4.0]), jnp.zeros(0), jnp.array([1.0]))[2])  # pushback at the input x = 1: [6.]
    step = open_step(b, [1.0], [6.0], duration=1.0)  # x = 1, and the load k (y - x) = 6 received at the output
    print(jax.tree_util.tree_leaves(step(b.P.init))[:2])   # position [4.], momentum [0.]: at rest
    two = two_beads(at_rest(0.75), at_rest(1.0), 1.0, 3.0)  # spring constants 1 and 3, y = 3/4, z = 1
    print(two.omega(jnp.array([0.75, 1.0]), jnp.zeros(0), jnp.array([0.0]))[2])  # pushback at x = 0: [0.75]

What the tests check, each of which could fail; every system is an arrangement run by the dynamics functor, and the
closedness check is an ordinary Jacobian beside those runs. ``test_the_drawn_bead_steps_as_one_box``: the bead as
drawn takes the same step as one box with the bead's cost, ``eqn.bead_step``. ``test_one_bead_receives_what_it_pushes_back``:
a bead is at rest, at durations 1/4 and 1, exactly when it receives at its output the load ``k (y - x)`` it pushes back
through its input. ``test_inward_pair_is_dC_and_closed_pushback_received_pair_is_not``: recording the inward load
``k (x - y)`` at the input makes the pair of loads the differential of the cost, ``eqn.bead_rest``, and closed;
recording the pushback instead does not. ``test_two_beads_carry_one_load_and_the_inner_inward_loads_cancel``: the two
beads rest with one load ``3/4`` on all three wires, each bead alone at rest told it, and the two inward loads on the
inner wire sum to 0. ``test_port_data_agree_with_two_springs_both_ends_inputs``: their port data ``(0, 1, -3/4, 3/4)``
are those of two springs joined at a mass with both ends inputs. ``test_springs_in_series_rest_as_one_spring``:
``ex.springs_rest`` as the book draws it (``two_springs``: a junction box and two stateless springs), with the
junction a frictionless mass or a configuration part, rests exactly at ``q = (k1 x1 + k2 x2)/(k1 + k2)``, with inward
end loads the differential of ``k_eff/2 (x2 - x1)^2``: at ``k = (1, 3)`` and ends ``(0, 1)``, ``q = 3/4`` and loads
``(-3/4, 3/4)``.

For agents: the heads before 2026-12-01 are in ``notes/P31-B-CH6-CH4-HISTORY-2026-12-01.md``.
"""

import jax
import jax.numpy as jnp
import numpy as np

from arrangements.arrangement import Arrangement, exact, zero_form
from arrangements.coalgebra import configuration, phase
from arrangements.functors import open_step
from arrangements.rvect import diagonal
from arrangements.wiring import compose_seq, parallel_arrangements, tensor_arrangements, trivial_parameter
from tests.bead import bead as drawn_bead, flat_bead

Z = jnp.zeros(0)
DURATIONS = (0.25, 1.0)


def mass(m, q0=0.0):
    return phase(diagonal(jnp.array([1.0 / m])), init=(jnp.array([q0]), jnp.array([0.0])))


def bead(m, k, y0=0.0):
    """Ch 3 ``ex.bead`` as drawn: a frictionless mass ``m`` at ``y0`` and a spring ``k``, nested (``tests/bead.py``)."""
    return drawn_bead(mass(m, y0), k)


def beads_wire():
    """The wiring diagram: first bead's output to second's input; external input to first; second's output out."""
    return Arrangement(
        P=trivial_parameter(), in_dim_M=2, out_dim_M=2, in_dim_N=1, out_dim_N=1,
        out_f=lambda q, m_: m_[1:], in_f=lambda q, m_, n: jnp.concatenate([n, m_[:1]]),
        omega=lambda q, m_, n: (Z, jnp.zeros(2), jnp.zeros(1)),
        label="wire",
    )


def two_beads(P1, P2, k1, k2):
    """``eqn.two_beads_at_rest``: beads of spring constants ``k1`` and ``k2`` filled by the frictionless masses ``P1`` and
    ``P2``, the first's output wired to the second's input."""
    return compose_seq(parallel_arrangements(drawn_bead(P1, k1), drawn_bead(P2, k2)), beads_wire())


def fixed(arr, n_in, xi_out, duration):
    s = arr.P.init
    s1 = open_step(arr, n_in, xi_out, check=2, duration=duration)(s)
    return all(
        bool(jnp.allclose(a, b, atol=1e-6))
        for a, b in zip(jax.tree_util.tree_leaves(s), jax.tree_util.tree_leaves(s1))
    )


def pushback(arr, q, n_in):
    return np.asarray(arr.omega(q, Z, jnp.asarray(n_in, dtype=float))[2])


def test_the_drawn_bead_steps_as_one_box():
    """The bead nested as ``eqn.bead_wd`` draws it takes the step ``eqn.bead_step`` of one box with its cost."""
    m, k, q0, p0 = 2.0, 1.5, 0.3, 0.7
    P = phase(diagonal(jnp.array([1.0 / m])), init=(jnp.array([q0]), jnp.array([p0])))
    drawn, flat = drawn_bead(P, k), flat_bead(P, k)
    assert drawn.label == "(bead_wiring . (mass || spring(1.5)))"
    for d in DURATIONS:
        for x, lam in [(1.0, 0.0), (-0.4, 2.0)]:
            a = jax.tree_util.tree_leaves(open_step(drawn, [x], [lam], check=2, duration=d)(drawn.P.init))
            b = jax.tree_util.tree_leaves(open_step(flat, [x], [lam], check=2, duration=d)(flat.P.init))
            y = q0 + d * p0 / m
            assert np.allclose(a[0], y) and np.allclose(a[1], p0 + d * (k * (x - y) + lam))
            assert np.allclose(a[0], b[0]) and np.allclose(a[1], b[1])


def test_one_bead_receives_what_it_pushes_back():
    k, x, y = 2.0, 1.0, 4.0
    b = bead(1.0, k, y)
    for d in DURATIONS:
        assert fixed(b, [x], [k * (y - x)], d)
        assert not fixed(b, [x], [k * (y - x) + 0.5], d)
    assert np.allclose(pushback(b, jnp.array([y]), [x]), k * (y - x))


def test_inward_pair_is_dC_and_closed_pushback_received_pair_is_not():
    k = 2.0

    def rest_pairs(v):
        x, y = v[:1], v[1:]
        xi_q, _, xi_n = bead(1.0, k).omega(y, Z, x)
        received = -xi_q  # condition (iv): xi_q + received = 0
        return jnp.concatenate([-xi_n, received]), jnp.concatenate([xi_n, received])

    v = jnp.array([1.0, 4.0])
    inward, _ = rest_pairs(v)
    dC = jax.grad(lambda u: 0.5 * k * (u[0] - u[1]) ** 2)(v)
    assert np.allclose(inward, dC)
    J_in, J_raw = jax.jacobian(lambda u: rest_pairs(u)[0])(v), jax.jacobian(lambda u: rest_pairs(u)[1])(v)
    assert np.allclose(J_in, J_in.T)
    assert not np.allclose(J_raw, J_raw.T)


def test_two_beads_carry_one_load_and_the_inner_inward_loads_cancel():
    k1, k2, x, z = 1.0, 3.0, 0.0, 1.0
    y = (k1 * x + k2 * z) / (k1 + k2)
    load = k1 * k2 / (k1 + k2) * (z - x)
    first, second = bead(1.0, k1, y), bead(1.0, k2, z)
    two = two_beads(mass(1.0, y), mass(1.0, z), k1, k2)
    assert two.label.count("mass") == 2 and two.label.count("spring") == 2
    for d in DURATIONS:
        assert fixed(two, [x], [load], d)              # the composite, external load on the last wire
        assert fixed(first, [x], [load], d)            # each part alone, told the load on its wires
        assert fixed(second, [y], [load], d)
    external_pushback = pushback(two, jnp.array([y, z]), [x])
    inner_pushback = pushback(second, jnp.array([z]), [y])
    assert np.allclose(external_pushback, load)
    assert np.allclose(inner_pushback, load)
    assert np.allclose(load - inner_pushback, 0.0)      # first's inward at its output, second's at its input


def test_port_data_agree_with_two_springs_both_ends_inputs():
    k1, k2, x1, x2 = 1.0, 3.0, 0.0, 1.0
    q = (k1 * x1 + k2 * x2) / (k1 + k2)
    springs = Arrangement(
        P=mass(1.0, q), in_dim_M=0, out_dim_M=0, in_dim_N=2, out_dim_N=0,
        out_f=lambda q_, m_: Z, in_f=lambda q_, m_, n: Z,
        omega=exact(lambda q_, m_, n: -0.5 * k1 * jnp.sum((n[0] - q_) ** 2) - 0.5 * k2 * jnp.sum((n[1] - q_) ** 2)),
        label="two_springs",
    )
    for d in DURATIONS:
        assert fixed(springs, [x1, x2], None, d)
    data_springs = np.concatenate([[x1, x2], -pushback(springs, jnp.array([q]), [x1, x2])])

    load = k1 * k2 / (k1 + k2) * (x2 - x1)
    two = compose_seq(parallel_arrangements(bead(1.0, k1, q), bead(1.0, k2, x2)), beads_wire())
    data_beads = np.concatenate([[x1, x2], -pushback(two, jnp.array([q, x2]), [x1]), [load]])
    assert np.allclose(data_springs, data_beads)
    assert np.allclose(data_beads, [0.0, 1.0, -0.75, 0.75])


# ---------------------------------------------------------------------------
# Ch 6 ex.springs_rest: two springs in series, drawn as the book draws them.
# ---------------------------------------------------------------------------


def junction(P):
    """The junction: a part reading out its displacement ``q``, with no inclination of its own."""
    return Arrangement(P=P, in_dim_M=0, out_dim_M=0, in_dim_N=0, out_dim_N=1,
                       out_f=lambda q, m_: q, in_f=lambda q, m_, n: Z, omega=zero_form, label="junction")


def spring(k):
    """A stateless spring receiving its two end displacements ``(a, b)``, cost ``k/2 (b - a)^2``."""
    return Arrangement(P=trivial_parameter(), in_dim_M=0, out_dim_M=0, in_dim_N=2, out_dim_N=0,
                       out_f=lambda q, m_: Z, in_f=lambda q, m_, n: Z,
                       omega=exact(lambda q, m_, n: -0.5 * k * (n[1] - n[0]) ** 2), label=f"spring({k:g})")


def two_springs(P, k1, k2):
    """``two_springs : 1 -> <R^2|R^0>``: the junction and the two springs in boxes; the first spring hears the free end
    ``x1`` and the junction, the second the junction and the free end ``x2``."""
    wire = Arrangement(P=trivial_parameter(), in_dim_M=4, out_dim_M=1, in_dim_N=2, out_dim_N=0,
                       out_f=lambda q, m_: Z,
                       in_f=lambda q, m_, n: jnp.concatenate([n[:1], m_, m_, n[1:]]),
                       omega=lambda q, m_, n: (Z, jnp.zeros(1), jnp.zeros(2)), label="wire")
    return compose_seq(tensor_arrangements([junction(P), spring(k1), spring(k2)]), wire)


def test_springs_in_series_rest_as_one_spring():
    """Predictions (e) and (f): ``ex.springs_rest``'s ``eqn.springs_series_rest``, with a mass and with a configuration
    part at the junction, at both durations."""
    k1, k2 = 1.0, 3.0
    k_eff = k1 * k2 / (k1 + k2)
    for x1, x2 in [(0.0, 1.0), (-2.0, 0.5), (1.5, 1.5)]:
        q = (k1 * x1 + k2 * x2) / (k1 + k2)
        for P in (mass(2.0, q), configuration(diagonal(jnp.array([0.3])), init=jnp.array([q]))):
            arr = two_springs(P, k1, k2)
            assert arr.label.count("spring") == 2 and "junction" in arr.label
            for d in DURATIONS:
                assert fixed(arr, [x1, x2], None, d)
            inward = -pushback(arr, jnp.array([q]), [x1, x2])
            assert np.allclose(inward, [k_eff * (x1 - x2), k_eff * (x2 - x1)])
            assert np.allclose(inward, jax.grad(lambda x: 0.5 * k_eff * (x[1] - x[0]) ** 2)(jnp.array([x1, x2])))
        off = two_springs(mass(2.0, q + 0.1), k1, k2)
        for d in DURATIONS:
            assert not fixed(off, [x1, x2], None, d)
    q = (k1 * 0.0 + k2 * 1.0) / (k1 + k2)
    assert q == 0.75
    assert np.allclose(-pushback(two_springs(mass(2.0, q), k1, k2), jnp.array([q]), [0.0, 1.0]), [-0.75, 0.75])
