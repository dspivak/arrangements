"""The motor: a switched winding on a wheel, filling the motor interface (book plan P119).

The book repo's ``notes/runs/motor-explained-b8318ae8/winding-motor.tex`` draws it as
``fig:assembly``; this module builds what that drawing shows, part by part, and nothing else.

* ``wheel``   ``1 -> <0|1>``: stores its angle and momentum ``(theta, p)``, reads out the angle,
  and responds to a load ``xi`` (a torque) by ``(p/mass, xi - drag p/mass)``. With ``drag = 0``
  it is the book's frictionless mass (Ch 6 ``eqn.rod_mass_tangent``), ``feeding_parts.mass``.
* ``winding`` ``1 -> <3|0>``: stores its flux coordinate ``phi``, inputs ``(V, d, theta)``,
  the supply voltage, the signed duty and the shaft angle. Its current is
  ``i = (phi - kt theta) / inductance``; its field is

      (d V - resistance i) dphi - d i dV + 0 dd + kt i dtheta,

  so its flux moves at ``d V - resistance i``, the supply receives the load ``-d i`` (the
  current the switch draws from it), and the shaft receives the torque ``kt i``.
* ``motor``   ``1 -> <2|1>``, the motor interface ``motorbox``: the wheel and the winding,
  filled into the static wiring that sends ``(V, d)`` from outside and the wheel's angle to the
  winding, and the wheel's angle out. Pullback through the angle's fork adds the winding's torque
  and whatever is attached to the shaft. Its configuration is ``(theta, phi)``, its state
  ``((theta, p), phi)``, and its field, computed by ``compose_seq``, is

      kt i dtheta + (d V - resistance i) dphi - d i dV + 0 dd.

* ``battery`` ``1 -> <0|1>``: stores its charge ``Q``, reads out ``full fade(Q / low)``
  (``fade`` the smooth step ``feeding.theta``), and its charge moves at the load it receives.
* ``drive``   ``1 -> <1|1>``: a supply's voltage plugged into a motor's voltage port; the duty
  comes in and the shaft angle goes out (``fig:drive``).

The duty's type is ``[-1, 1]`` (an ideal averaged reversing switch, the sheet's proposal); the
library is on ``R^n`` and does not enforce it, so a caller keeps the duty there.

Every part steps by ``feeding_parts._integrator``: one Euler round (``stages=1``) or classical
Runge-Kutta (``stages=4``), of length ``h`` times the step's duration.

Claude Opus 5.5, session 1e20c8ca, 2026-12-02, for P119 (a) (David, 2026-12-02, c365ebb4: "i'd
like it to be the official version of motor throughout the book and library").
"""
from __future__ import annotations

from typing import Sequence

import jax.numpy as jnp
from jax import Array

from .arrangement import Arrangement, zero_form
from .feeding import theta as fade
from .feeding_parts import _integrator, fill, nonpositive, transfer

EMPTY = jnp.zeros(0)


def current(flux: Array, angle: Array, kt: float, inductance: float) -> Array:
    """The winding's current ``(flux - kt angle) / inductance``."""
    return (flux - kt * angle) / inductance


def wheel(mass: float, drag: float = 0.0, angle: float = 0.0, momentum: float = 0.0, label: str = "wheel", *,
          stages: int = 1, h: float = 1.0) -> Arrangement:
    """The wheel ``1 -> <0|1>``: stores ``(theta, p)``, reads out ``theta``, and responds to a torque
    ``xi`` by ``(p/mass, xi - drag p/mass)``, so it loses ``drag (p/mass)^2`` to friction."""
    if nonpositive(mass):
        raise ValueError("a wheel's mass is positive")
    if drag < 0:
        raise ValueError("a wheel's drag is not negative")
    P = _integrator(jnp.array([angle, momentum], dtype=float), lambda s: s[:1],
                    lambda s, xi: jnp.stack([s[1] / mass, xi[0] - drag * s[1] / mass]), stages, h, label)
    return Arrangement(P, 0, 0, 0, 1, lambda q, m: q, lambda q, m, n: EMPTY, zero_form,
                       f"{label}(mass={mass:g},drag={drag:g})")


def winding(kt: float, inductance: float, resistance: float = 0.0, flux: float = 0.0, label: str = "winding", *,
            stages: int = 1, h: float = 1.0) -> Arrangement:
    """The switched winding ``1 -> <3|0>``, inputs ``(V, d, theta)``: stores its flux coordinate
    ``phi`` and has the field ``(d V - resistance i) dphi - d i dV + 0 dd + kt i dtheta``,
    ``i = (phi - kt theta) / inductance``."""
    if nonpositive(inductance):
        raise ValueError("a winding's inductance is positive")
    if resistance < 0:
        raise ValueError("a winding's resistance is not negative")
    P = _integrator(jnp.array([flux], dtype=float), lambda s: s, lambda s, xi: xi, stages, h, label)

    def omega(q, m, n):
        V, d, x = n[0], n[1], n[2]
        i = current(q[0], x, kt, inductance)
        return (jnp.stack([d * V - resistance * i]), EMPTY, jnp.stack([-d * i, jnp.zeros_like(d), kt * i]))

    return Arrangement(P, 0, 0, 3, 0, lambda q, m: EMPTY, lambda q, m, n: EMPTY, omega,
                       f"{label}(kt={kt:g},L={inductance:g},R={resistance:g})")


def motor(*, mass: float, kt: float, inductance: float, resistance: float = 0.0, drag: float = 0.0,
          angle: float = 0.0, momentum: float = 0.0, flux: float = 0.0, label: str = "motor",
          stages: int = 1, h: float = 1.0) -> Arrangement:
    """The motor ``1 -> <2|1>`` (``fig:assembly``): inputs the supply voltage ``V`` and the signed
    duty ``d``, output the shaft angle ``theta``. ``fill([wheel, winding], wires)``, where the static
    wiring sends ``(V, d, theta)`` to the winding and ``theta`` out.

    Its state is ``((theta, p), phi)`` and ``flux`` sets the starting ``phi``; the starting current
    is ``(flux - kt angle) / inductance``."""
    step = dict(stages=stages, h=h)
    parts = [wheel(mass, drag, angle, momentum, f"{label} wheel", **step),
             winding(kt, inductance, resistance, flux, f"{label} winding", **step)]
    wires = transfer(label, 3, 1, 2, 1, lambda m, n: jnp.stack([n[0], n[1], m[0]]), lambda m: m)
    return fill(parts, wires)


def battery(full: float, low: float, charge: float, label: str = "battery", *,
            stages: int = 1, h: float = 1.0) -> Arrangement:
    """The battery ``1 -> <0|1>``: stores its charge ``Q``, reads out ``full fade(Q / low)``, and its
    charge moves at the load it receives (a current drawn out of it is a negative load)."""
    if nonpositive(low):
        raise ValueError("the charge at which a battery fades is positive")
    P = _integrator(jnp.array([charge], dtype=float), lambda s: full * fade(s / low), lambda s, xi: xi, stages, h, label)
    return Arrangement(P, 0, 0, 0, 1, lambda q, m: q, lambda q, m, n: EMPTY, zero_form, f"{label}(V={full:g})")


def drive(supply: Arrangement, motors: Sequence[Arrangement] | Arrangement, label: str = "drive") -> Arrangement:
    """A supply ``1 -> <0|1>`` plugged into the voltage port of each motor ``1 -> <2|1>``
    (``fig:drive``): ``1 -> <k|k>`` for ``k`` motors, the duties in and the shaft angles out.
    The motors' loads on the voltage, their signed currents, add at the supply."""
    motors = [motors] if isinstance(motors, Arrangement) else list(motors)
    k = len(motors)
    for mo in motors:
        if (mo.in_dim_N, mo.out_dim_N) != (2, 1):
            raise ValueError(f"a motor is 1 -> <2|1>; got <{mo.in_dim_N}|{mo.out_dim_N}>")

    def route(m, n):
        return jnp.stack([x for j in range(k) for x in (m[0], n[j])])

    return fill([supply, *motors], transfer(label, 2 * k, 1 + k, k, k, route, lambda m: m[1:]))
