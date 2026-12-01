# P31 (b) for Ch 6 and Ch 4: the heads before 2026-12-01

The module docstrings of the seven files the book's Ch 6 (`6-behavior.tex`) and Ch 4
(`4-communication-and-attention.tex`) link by `\arrcode`, as they stood before the book plan's P31 (b) gave
them reader-facing heads (Claude Opus 5.5, session f1cd6b66, 2026-12-01). Kept verbatim, for agents.

## `tests/test_rest_output_sign.py` (Ch 6 l.875, ex.bead_rest)

```
Book Ch 5 ``sec.arrangements_at_rest``, the paragraph after ``def.rest_relation``: why the load at an input port is
recorded with a minus and the load at an output port without one (Claude Opus 5.5, ccc7e1fe, 2026-11-04; the book's
outward loads became inward loads on 2026-11-05, 3f86af4b, and these predictions were negated with them).

Every system here is an arrangement run by the dynamics functor: ``open_step`` is ``Phi``'s step, checked against it.
The two beads are built with ``parallel_arrangements`` and ``compose_seq`` from a wiring lens. A state is at rest when a
step leaves it fixed, under the input value and the output load it is told. The closedness check is an ordinary
Jacobian of the rest map beside those runs.

Predictions, written before the first run: (a) a bead with input x, output y and stiffness k is at rest with zero
momentum exactly when the load it receives at its output is k(y - x), and it then pushes back the same k(y - x); (b) its
inward pair (minus pushback, received) is dC for C = k/2 (x-y)^2 and is closed, while the pair (pushback, received) is
not; (c) two beads of stiffness 1 and 3, ends 0 and 1, wired output to input, rest with y = 3/4 and one load 3/4 on all
three wires, the inward loads on the inner wire cancelling; (d) their port data (0, 1, -3/4, 3/4) equal those of two
springs joined at a mass with both ends inputs, though the far end is an output in one and an input in the other.
(a)-(c) are Ch 5 ``ex.bead_rest``.

Added for Ch 5 ``ex.springs_rest`` (Claude Opus 5.5, 00f2d232, 2026-11-12), predictions before the code: (e) the two
springs as the book draws them, a junction box and two stateless spring boxes wired to the two free ends, rest at both
durations exactly when the junction sits at ``(k1 x1 + k2 x2)/(k1 + k2)`` with zero momentum, and the inward end loads
are ``dC_eff`` for ``C_eff = k_eff/2 (x2 - x1)^2``, ``k_eff = k1 k2/(k1 + k2)``; at ``k = (1, 3)``, ends ``(0, 1)``:
junction ``3/4``, loads ``(-3/4, 3/4)``; (f) the same with the junction a configuration part of response ``eta``.
```

## `tests/test_p53l_families.py` (Ch 6 l.1094, exc.rest_isotropic)

```
P53 (l): families closed under nesting in arr, each checked on a branching composite.

Book repo ``notes/runs/p53l-2e8eeac1/RESULTS.md`` (Claude Opus 5.5, 2e8eeac1, 2026-10-21) has the proofs; these
tests check them on data. Every composite is built with ``compose_seq`` and ``parallel_arrangements`` (the book's
``eqn.arr_compose``, ``eqn.stateless_composite_effort``, ``eqn.arr_tensor``) and every step is taken by ``closed_step``,
the dynamics functor's step. The branching composite throughout is ``b . (a1 (x) a2)``: two systems filling the two
internal boxes of ``b``, whose delivery copies the external input to both.

- potential-free: arrangements whose stateless arrangement is static (effort field 0) stay so;
- linear: linear readout, delivery and effort field stay linear, and a closed linear composite steps linearly;
  exact (symmetric) ones stay symmetric; the rest relation of the composite system is Lagrangian;
- reciprocal: the rest set of a nonlinear system with closed effort field and critical matter is isotropic, and the
  identity B^*(-theta_M + theta_N) = pi^* omega - <xi_q, dq> behind it holds on an arrangement with all four ports;
- mirror: a Bayes step is the exact flow (steps compose as durations add); two beliefs whose cost is affine in each
  but couples them are not;
- quadratic: the composite's tangent response is the block-diagonal constant symmetric sharp;
- (l2) open reaction networks glued along species by a junction (P54 (a) Prop. C) read as the glued network, with
  stoichiometry and two ports on one junction, and closed they step by Baez--Pollard's rate equation; resistor
  circuits glued at nodes rest in Baez--Fong's black box;
- (l3) learners: a branching composite of learners closed by a datum and a loss takes the gradient step of the
  composite loss; an orthogonal change of parameters gives an isomorphic arrangement, q = 2p does not;
- (l4) the prediction market's trust boxes, nested, step as the compositor's flat trust at unit duration only, and
  the Hebbian draft's operation steps as the draft says, its compositor W + W' commuting with unit steps without
  being a morphism of arrangements.
```

## `tests/test_energy_ports.py` (Ch 6 l.1210, ex.bead_energy)

```
Energy through ports (book Ch 5 ``thm.energy_ports``, plan §5.9 item 92; run notes ``notes/runs/p76e-5c9967d2/`` in the book).

On a linear exact-inclination arrangement whose integrator is a tensor of masses, the kept energy

    E(t) = sum p_i^2 / (2 m_i) - (1/2) (A y_{t-1}) (y_t)

changes at each round by the work at the external interface less the work at the internal one, where the work is the inward loads
paired with the central difference of the values; and it adds over composites. So a closed arrangement keeps it, at every duration.

Every test runs a composed arrangement through ``PhiK`` and reads its label. Every test says which of three things it does (the
convention of test_rendezvous.py): reproduce a CLOSED FORM, check a DISCRETE ANALOGUE, or merely ILLUSTRATE. All of these could have
come out otherwise: the balance is an identity in the step, and the tests would fail if the book's step, or its signs, were not the
ones the proof uses.

Claude Opus 5.5, session 5c9967d2, 2026-11-05.
```

## `tests/test_solutions_waiting.py` (Ch 6 l.1350, ex.waiting_rod_mass)

```
Book Ch 5 ``sec.solutions``: ``ex.waiting_rod_mass``, ``exc.decay_growth`` and the composition law of
``prop.solutions_functor`` (Claude Opus 5.5, c9fce825, 2026-11-03).

The library has no tangent arrangements, so a solution is approached by running an arrangement at shrinking
durations: each arrangement here is built in ``arr`` and run by the dynamics functor ``Phi`` (``closed_step`` is
``Phi``'s step, checked against it). The composition law is checked exactly at each duration, one step at a time,
which is the law of ``prop.solutions_functor`` before the limit: a run of the composite is a pair of runs of the parts
that agree on the shared port, value and load.

Predictions, written before the first run: (a) a motionless rod segment stays put; (b) a mass on a spring has error
against the book's formula that halves with the duration, and returns after 2 pi / nu up to that error; (c) decay
and growth are matched by ``h(s) = 1/s`` with error that shrinks with the duration; (d) the composite
closed system and the whole chain have equal states at every step; (e) each part alone, told the whole's value and
load at the shared port, reproduces its own state at every step; (f) the unit changes nothing.
```

## `tests/test_linear_superposition.py` (Ch 6 l.1453, sec.linear_tangent)

```
Book Ch 5 ``sec.linear_tangent``: solutions of linear arrangements add (Claude Opus 5.5, 18e9ed1c, 2026-11-05).

The library has no tangent arrangements, so a solution is approached by running an arrangement at shrinking
durations, as in ``tests/test_solutions_waiting.py``: each arrangement here is built in ``arr`` and run by the
dynamics functor ``Phi``. The integrators are the rod segment and the mass; the coupling is linear. One step of such an
arrangement is already linear in the state and the port data, so superposition is checked exactly at each duration.

Predictions, written before the first run: (a) on a composite with two inputs, a rod segment and a mass under one
coupler, the run from ``a s + b s'`` under the push ``a l + b l'`` is ``a`` times the first run plus ``b`` times the
second, at every step, up to rounding; (b) the same with an identity composed in, so the unit changes nothing;
(c) the closed composite's state approaches ``expm(tau G)`` with error that halves with the duration, where ``G`` is
its differential equation as a matrix; (d) a gain, out-transfer ``(x, q) |-> q x``, is linear in ``x`` at each ``q`` and
fails (a), by a factor of ``2`` when both ``x`` and the load are doubled; (e) a quadratic cost ``x^2 / 2`` under an
in-transfer ``n |-> n^2`` has a composite effort field that is not linear, ``8`` times at twice the point.
```

## `tests/test_modes.py` (Ch 6 l.1541, ex.modes_chain)

```
Book Ch 5 ``sec.modes``: one chain with two matters (``ex.modes_chain``), and the swing (``ex.swing``) (Claude Opus 5.5,
d4e65d6e, 2026-11-05).

The library has no tangent arrangements, so a solution is approached by running an arrangement at shrinking durations.
Every arrangement here is built in ``arr`` and run by the dynamics functor (``Phi`` and ``PhiK``); the expected curves
are the book's formulas. The push arrives through a part with a clock, label ``(ports . (clock || swing))``.

Predictions, written before the first run: (a) three rod segments started at a shape with stiffness eigenvalue ``mu``
keep the shape and scale by ``e^{-mu t}``; (b) three masses on the same wiring started at that shape keep it and swing as
``cos(sqrt(mu) t)``; (c) a mass on a spring from rest, pushed by ``cos(nu t)`` at its own rate, follows
``t sin(nu t) / (2 m nu)``; (d) pushed at ``0.7 nu`` from the mode's state, it follows ``cos(w t) / (kappa - m w^2)``;
(e) with drag ``gamma``, pushed at ``nu``, it settles to amplitude ``1 / (gamma nu)``. In each, the error against the
formula halves with the duration, except (e), where it is read at the settled amplitude.
```

## `tests/test_predictor.py` (Ch 4 l.1930, sec.predictor_active)

```
A predictor beside a physical system, one-way and active (book Ch 4 ``sec.predictor_active``; book plan
P84 (g), Claude Opus 5.5, 4eacd80b).

A free mass beside a predictor whose model says the hidden state decays to 0. Heard through the load-free,
unilateral sensor, the mass never feels the predictor; with the sensor removed, the predictor's prediction error
comes back along the wire and pulls the mass to where the model says it goes. With learning on, the one-way
predictor's model learns that the mass does not decay, while the active one makes the mass fit its model.
```
