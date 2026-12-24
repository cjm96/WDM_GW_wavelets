import numpy as np
import jax.numpy as jnp
from jax.scipy.special import beta

from WDM.code.utils.Meyer import Meyer, nu_d


#: Gauss-Legendre nodes on each smooth piece of the window, before the extra
#: nodes `_quadrature` adds for the oscillation of the integrand.
NUM_QUADRATURE_NODES = 64


def window_in_bins(u : jnp.array, d : int, A_frac : float) -> jnp.array:
    r"""
    The Meyer window as a function of frequency in units of :math:`\Delta F`,
    :math:`\Phi(u)=\sqrt{\Delta F}\,\tilde{\Phi}(u\Delta F)`, normalised so
    that :math:`\int\mathrm{d}u\,\Phi(u)^2=1`.

    Parameters
    ----------
    u : jnp.ndarray
        Frequency in units of :math:`\Delta F`.
    d : int
        Steepness parameter of the window.
    A_frac : float
        Bandwidth fraction of the flat top.

    Returns
    -------
    Phi : jnp.ndarray
        The window, shaped like `u`.
    """
    two_pi = 2.*jnp.pi
    return jnp.sqrt(two_pi) * Meyer(two_pi*jnp.asarray(u), d,
                                    A_frac*two_pi, (1.-2.*A_frac)*two_pi)


def window_derivative_in_bins(u : jnp.array,
                              d : int,
                              A_frac : float) -> jnp.array:
    r"""
    The derivative :math:`\Phi'(u)=\mathrm{d}\Phi/\mathrm{d}u` of
    `window_in_bins`. It is non-zero only on the roll-off,
    :math:`A<|u|<A+B`.

    Parameters
    ----------
    u : jnp.ndarray
        Frequency in units of :math:`\Delta F`.
    d : int
        Steepness parameter of the window.
    A_frac : float
        Bandwidth fraction of the flat top.

    Returns
    -------
    dPhi : jnp.ndarray
        The derivative, shaped like `u`.
    """
    u = jnp.asarray(u)
    B_frac = 1. - 2.*A_frac
    y = jnp.clip((jnp.abs(u) - A_frac)/B_frac, 0., 1.)
    dnu_dy = (y*(1. - y))**(d - 1) / beta(d, d)
    return -jnp.sign(u) * 0.5*jnp.pi*dnu_dy/B_frac \
                * jnp.sin(0.5*jnp.pi*nu_d(y, d))


def _quadrature(kinks : list, x_max : float) -> tuple:
    r"""
    Gauss-Legendre nodes and weights on each interval between consecutive
    `kinks`, with enough nodes per interval to resolve
    :math:`\cos(\pi u x)` up to :math:`|x|=` `x_max`.
    """
    nodes, weights = [], []
    for a, b in zip(kinks[:-1], kinks[1:]):
        num = NUM_QUADRATURE_NODES + int(np.ceil(0.5*np.pi*x_max*(b - a)))
        g, w = np.polynomial.legendre.leggauss(num)
        nodes.append(0.5*(b - a)*g + 0.5*(b + a))
        weights.append(0.5*(b - a)*w)
    return np.concatenate(nodes), np.concatenate(weights)


def filter_functions(x : jnp.array, d : int, A_frac : float) -> jnp.array:
    r"""
    The time-delay filters as functions of :math:`x=\ell-\delta/\Delta T`,

    .. math::
        T(x)=\int\mathrm{d}u\,\Phi(u)^2\cos(\pi u x) , \qquad
        T'(x)=\int\mathrm{d}u\,\Phi\left(u-\tfrac12\right)
                              \Phi\left(u+\tfrac12\right)\cos(\pi u x) ,

    .. math::
        Q(x)=\int\mathrm{d}u\,\left[
             \Phi'\left(u-\tfrac12\right)\Phi\left(u+\tfrac12\right)
            -\Phi\left(u-\tfrac12\right)\Phi'\left(u+\tfrac12\right)
             \right]\cos(\pi u x) ,

    and their derivatives with respect to :math:`x`. Here :math:`\Phi` is the
    window in units of :math:`\Delta F` (`window_in_bins`) and :math:`\Phi'`
    its derivative. These are :math:`T_{\ell}(\delta)`,
    :math:`T'_{\ell}(\delta)` and :math:`\Delta F\,Q^{+1}_{\ell}(\delta)` for
    every tiling: they depend on the window shape alone. The filter for the
    other neighbouring band is :math:`Q^{-1}_{\ell}=-Q^{+1}_{\ell}`, and a
    delay derivative is
    :math:`\partial_{\delta}=-\Delta T^{-1}\,\mathrm{d}/\mathrm{d}x`.

    Every window product is even and smooth between the window's kinks, so
    each integral is a Gauss-Legendre sum over :math:`u\geq0`, split there.

    Parameters
    ----------
    x : jnp.ndarray
        :math:`\ell-\delta/\Delta T`. Any shape.
    d : int
        Steepness parameter of the window.
    A_frac : float
        Bandwidth fraction of the flat top.

    Returns
    -------
    filters : jnp.ndarray
        shape=(6,)+x.shape. In order: :math:`T'`, :math:`T`,
        :math:`\mathrm{d}T'/\mathrm{d}x`, :math:`\mathrm{d}T/\mathrm{d}x`,
        :math:`Q`, :math:`\mathrm{d}Q/\mathrm{d}x`.
    """
    x = jnp.asarray(x)
    x_max = float(jnp.max(jnp.abs(x))) if x.size else 0.0

    edge = 1. - A_frac                      # where the window reaches zero

    # Phi(u)^2: kinks where |u| meets A_frac or the edge
    u, w = _quadrature(sorted({0., A_frac, edge}), x_max)
    weights_T = w * window_in_bins(u, d, A_frac)**2

    # Phi(u-1/2)Phi(u+1/2) is zero beyond u = edge - 1/2; kinks where u -+ 1/2
    # meets +-A_frac or +-edge
    top = edge - 0.5
    kinks = {0., top} | {k for c in (A_frac, edge) for k in (0.5 - c, c - 0.5)
                         if 0. < k < top}
    up, wp = _quadrature(sorted(kinks), x_max)
    weights_Tp = wp * window_in_bins(up - 0.5, d, A_frac) \
                    * window_in_bins(up + 0.5, d, A_frac)
    weights_Q = wp * (window_derivative_in_bins(up - 0.5, d, A_frac)
                      * window_in_bins(up + 0.5, d, A_frac)
                      - window_in_bins(up - 0.5, d, A_frac)
                      * window_derivative_in_bins(up + 0.5, d, A_frac))

    flat = x.reshape(-1)
    phase, phase_p = jnp.pi*jnp.outer(flat, u), jnp.pi*jnp.outer(flat, up)
    cos, cos_p = 2.*jnp.cos(phase), 2.*jnp.cos(phase_p)
    sin, sin_p = 2.*jnp.sin(phase), 2.*jnp.sin(phase_p)

    T, dT = cos @ weights_T, -sin @ (jnp.pi*u*weights_T)
    Tp, dTp = cos_p @ weights_Tp, -sin_p @ (jnp.pi*up*weights_Tp)
    Q, dQ = cos_p @ weights_Q, -sin_p @ (jnp.pi*up*weights_Q)

    return jnp.stack([Tp, T, dTp, dT, Q, dQ]).reshape((6,) + x.shape)


def build_filter_tables(lags : jnp.array,
                        delta_over_dT : jnp.array,
                        d : int,
                        A_frac : float) -> jnp.array:
    r"""
    Evaluate the time-delay filters on a grid of lags and delays,
    :math:`T_{\ell}(\delta)=T(\ell-\delta/\Delta T)` and likewise for the
    others; see `filter_functions`.

    Parameters
    ----------
    lags : jnp.ndarray
        The time index differences :math:`\ell`, dtype=int, shape=(A,).
    delta_over_dT : jnp.ndarray
        The time delays in units of :math:`\Delta T`, shape=(B,).
    d : int
        Steepness parameter of the window.
    A_frac : float
        Bandwidth fraction of the flat top.

    Returns
    -------
    tables : jnp.ndarray
        shape=(6, A, B), ordered as in `filter_functions`.
    """
    x = jnp.asarray(lags)[:, jnp.newaxis] \
            - jnp.asarray(delta_over_dT)[jnp.newaxis, :]
    return filter_functions(x, d, A_frac)
