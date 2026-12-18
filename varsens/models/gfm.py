"""Grid-forming and grid-following converter building blocks (RMS / phasor domain).

All quantities are per unit on the converter base; complex phasors are expressed
in the common network reference frame rotating at nominal frequency.
"""
import jax.numpy as jnp

WB = 2 * jnp.pi * 50.0  # base angular frequency (rad/s)


def gfm_emf(delta, Qf, P):
    """Internal EMF of a VSM/droop GFM: E = V0 - n_q (Q_f - Q*)."""
    E = P["V0"] - P["nq"] * (Qf - P["Qref"])
    return E * jnp.cos(delta), E * jnp.sin(delta)


def gfm_current_eqs(er, ei, vr, vi, ir, ii, Xf, Imax, limited):
    """Algebraic converter-current equations.

    Normal mode   : i = (e - v) / (j Xf)       (voltage source behind filter reactance)
    Limited mode  : i = Imax * i_ref / |i_ref| (current saturation, angle preserved)
    """
    irr = (ei - vi) / Xf          # Re{(e - v)/(jXf)}
    iri = -(er - vr) / Xf         # Im{(e - v)/(jXf)}
    if limited:
        mag = jnp.sqrt(irr ** 2 + iri ** 2)
        return jnp.stack([ir * mag - Imax * irr, ii * mag - Imax * iri])
    return jnp.stack([ir - irr, ii - iri])


def gfm_iref_sq(er, ei, vr, vi, Xf):
    irr = (ei - vi) / Xf
    iri = -(er - vr) / Xf
    return irr ** 2 + iri ** 2


def vsm_rhs(delta, omega, Qf, Pe, Qe, P, omega_ref=1.0):
    """VSM / droop swing dynamics:  M w' = P* - Pe - D (w - 1)."""
    ddelta = WB * (omega - omega_ref)
    domega = (P["Pref"] - Pe - P["D"] * (omega - 1.0)) / P["M"]
    dQf = (Qe - Qf) / P["tau_q"]
    return ddelta, domega, dQf
