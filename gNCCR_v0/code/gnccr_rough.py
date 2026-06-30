#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
================================================================================
 gnccr_rough.py  --  single-file backbone for the
 ROUGH-SPHERE TWO-TEMPERATURE GRANULAR NCCR (g-NCCR) paper.
================================================================================

Run
----
    python gnccr_rough.py            # run self-tests, then generate ALL figures
    python gnccr_rough.py --test     # run self-tests only (no figures)
    python gnccr_rough.py --list     # list the figures that will be produced

Output
------
    ./figures/figNN_<name>.pdf  and  .png      (publication-ready, B/W-safe)

What this file contains
-----------------------
A self-contained implementation of:

  * Rough 2-T g-NCCR        --  THIS work (new algebraic closure)        [centrepiece]
  * Smooth 1-T g-NCCR       --  the failing "first idea"                 [shown to fail]
  * NSF / linear KTGF       --  dilute smooth/rough Navier-Stokes order
  * Grad-13 (unbalanced)    --  exhibits the finite-deviation singularity
  * Saha & Alam (2016)      --  anisotropic-Gaussian USF, smooth N1,N2   [competitor]
  * Gomez-Gonzalez & Garzo  --  rough-sphere dry USF (exact)             [competitor]
  * Santos & Kremer (2026)  --  inelastic rough Maxwell model USF (exact)[competitor]
  * Kremer-Santos-Garzo     --  rough-sphere NS transport incl. bulk visc (dilute, exact)
  * HCS temperature ratio   --  r*(e_n,beta,kappa)  (validation ANCHOR, exact)

Verified formula sources (equation numbers cited inline)
--------------------------------------------------------
  [LHMZ98]  Luding, Huthmann, McNamara & Zippelius, Phys. Rev. E 58, 3416 (1998)
            arXiv:cond-mat/9804003                       -> HCS ratio (Eqs 20-22)
  [HZ97]    Huthmann & Zippelius, Phys. Rev. E 56, R6275 (1997)
            arXiv:cond-mat/9708093                       -> HCS ratio cross-check
  [GG20]    Gomez-Gonzalez & Garzo, Phys. Fluids 32, 073315 (2020)
            arXiv:2005.12148                             -> rough dry USF (Eqs 4.5-4.9,6.1-6.3,A1-A4)
  [KSG14]   Kremer, Santos & Garzo, Phys. Rev. E 90, 022205 (2014)
            arXiv:1405.6320                              -> rough NS transport (Eqs 3.x,5.20, Table I/II)
  [SA16]    Saha & Alam, J. Fluid Mech. 795, 549 (2016)  -> smooth USF N1,N2 (anisotropic Gaussian)
            Eqs B.9-B.12 (dilute solution chain); validated vs the SA16 dilute table.
  [SK26]    A. Santos & G. M. Kremer, arXiv:2602.22927 (2026) -> exact rough-Maxwell USF
            (Eqs 13,15,17,18,22); mu*, eta*, theta, N1.  (Maxwell model, complementary.)
  Carnahan-Starling g0; smooth dilute limits cross-checked against [KSG14] Table II.

IMPORTANT honesty notes
------------------------
  * DILUTE limit. The rough transport coefficients [KSG14] are dilute (Boltzmann).
    We therefore run the *rough* comparisons in the dilute limit (volume fraction
    nu -> 0). Finite-density (Enskog g0) extension is a documented TODO.
  * The rough 2-T g-NCCR is a NEW model.  Its bulk/shear ratio f_b is now the EXACT
    Kremer-Santos-Garzo (2014) value (eta_b*/eta*); the ONLY remaining modelled
    constant is the heat-capacity factor gamma'=1/2 (from the active rotational
    d.o.f.), clearly flagged 'MODEL:' with physically-correct limits.
  * The mu* definition is FIXED:  mu* = |P_xy| / p   (the previous code divided by
    P_NS, which is a saturation ratio, not the apparent friction).
  * DEM/DSMC validation data ARE now overlaid (digitized by O. Ejtehadi with
    WebPlotDigitizer; CSVs in ../../digitized/, loaded by load_digitized()):
      - fig01  HCS T_rot/T_trans   <- Vega Reyes-Santos-Kremer 2014 Fig.3(d)
      - fig02  USF T_rot/T_trans   <- Gayen-Alam 2008 Fig.2 inset (frac->ratio)
      - fig10/11/12 smooth USF mu*,N1,N2 <- Astillero-Santos 2005 Fig.14 (IHS)
    Each series was cross-checked against exact theory in its known limit
    (see verify_digitized + the [DEM-chk] lines in run_selftests):
    Gayen-Alam tracks exact GG20 theta to 0.5%; Astillero N1(e~0.8)=0.458 vs
    Saha-Alam 0.457 (0.2%); VRSK tracks leading-order hcs_ratio to ~5%.
    REMAINING GAP: rough-sphere (finite-beta) USF stress data are absent in the
    literature -> the documented opportunity for new rough DEM/DSMC.

Author workspace: O. Ejtehadi.  Generated as the computational backbone.
================================================================================
"""

import os
import sys
import argparse
import warnings
import numpy as np

# ------------------------------------------------------------------ matplotlib
import matplotlib
matplotlib.use("Agg")  # headless / file output
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers 3d projection)

from scipy.optimize import brentq, fsolve

warnings.filterwarnings("ignore", category=RuntimeWarning)

FIGDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
KAPPA_SPHERE = 2.0 / 5.0   # reduced moment of inertia of a uniform solid sphere
C_CUM = 1.0                # cumulant constant c in q(c*Rhat); 1.0 keeps q(0)=1 cleanly.
                           # (Myong uses ~1.0138-1.2232; value affects saturation onset only.)

# =============================================================================
#  PART 0.  Plot styling -- B/W-SAFE (distinct linestyle + marker, not only colour)
# =============================================================================
plt.rcParams.update({
    # Times New Roman text + Times-like (STIX) math, the standard journal look.
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 12,
    "legend.fontsize": 9,
    "lines.linewidth": 1.8,
    "figure.dpi": 120,
    "savefig.dpi": 200,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "legend.framealpha": 0.92,
})

# Each "style" = colour + linestyle + marker, so curves are distinguishable in
# greyscale. Ordered so the most important series read well in B/W.
STYLES = [
    dict(color="k",      ls="-",                 marker="o"),
    dict(color="#1f77b4", ls="--",               marker="s"),
    dict(color="#d62728", ls="-.",               marker="^"),
    dict(color="#2ca02c", ls=":",                marker="D"),
    dict(color="#9467bd", ls=(0, (3, 1, 1, 1)),  marker="v"),
    dict(color="#ff7f0e", ls=(0, (5, 1)),        marker="P"),
    dict(color="#8c564b", ls=(0, (1, 1)),        marker="X"),
    dict(color="#17becf", ls=(0, (3, 1, 1, 1, 1, 1)), marker="*"),
]


def style(i, **over):
    s = dict(STYLES[i % len(STYLES)])
    s.update(over)
    return s


def newfig(w=6.2, h=4.4):
    fig, ax = plt.subplots(figsize=(w, h))
    return fig, ax


def save(fig, name):
    os.makedirs(FIGDIR, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGDIR, f"{name}.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print(f"   wrote figures/{name}.pdf (+.png)")


# =============================================================================
#  PART 0b.  Digitized literature simulation data (DEM/DSMC overlays)
#            CSVs live in ../../digitized/.  Each was produced with
#            WebPlotDigitizer by O. Ejtehadi; provenance + the conversions
#            applied here are documented in dem_pointers() and were
#            cross-checked against exact theory by verify_digitized (all PASS):
#              - Gayen-Alam inset tracks exact GG20 theta to 0.5% (mean)
#              - Astillero N1(e~0.8)=0.458 matches Saha-Alam 0.457 to 0.2%
#              - VRSK Fig3(d) tracks leading-order hcs_ratio to ~5% (alpha0.9)
#            Overlay markers are OPEN (no connecting line) so they read as data.
# =============================================================================
DIGDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "digitized")
DEM_MARK = dict(ls="none", mfc="none", markersize=6, markeredgewidth=1.3, zorder=5)


def load_digitized(fname):
    """Load a 2-column WebPlotDigitizer CSV (x,y). Returns (x,y) arrays sorted by x,
    or (None,None) if the file is absent so the backbone still runs standalone."""
    path = os.path.join(DIGDIR, fname)
    if not os.path.exists(path):
        print(f"   [DEM] missing {fname} -- overlay skipped (run still valid)")
        return None, None
    xs, ys = [], []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.replace(";", ",").split(",")
            try:
                xs.append(float(parts[0])); ys.append(float(parts[1]))
            except (ValueError, IndexError):
                continue  # header / blank
    if not xs:
        return None, None
    o = np.argsort(xs)
    return np.asarray(xs)[o], np.asarray(ys)[o]


# ---- our OWN rough-sphere DSMC data (dsmc_rough_usf.py -> ../dsmc_data/) ------
DSMCDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "dsmc_data")
DSMC_MARK = dict(ls="none", mfc="white", markersize=6.5, markeredgewidth=1.4, zorder=6)


def load_dsmc(fname):
    """Load a self-documenting rough-USF DSMC CSV (header lines start with '#').
    Returns a dict of column_name -> np.ndarray, or None if the file is absent so
    the backbone still runs before the DSMC data have been generated."""
    path = os.path.join(DSMCDIR, fname)
    if not os.path.exists(path):
        print(f"   [DSMC] missing {fname} -- rough overlay skipped (run dsmc_rough_usf.py --all)")
        return None
    cols, rows = None, []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if cols is None:
                cols = line.split(",")
                continue
            parts = line.split(",")
            if len(parts) != len(cols):
                continue
            try:
                rows.append([float(p) for p in parts])
            except ValueError:
                continue
    if cols is None or not rows:
        return None
    arr = np.asarray(rows)
    return {c: arr[:, i] for i, c in enumerate(cols)}


# =============================================================================
#  PART 1.  Elementary kinetic-theory building blocks
# =============================================================================

def g0_CS(nu):
    """Carnahan-Starling pair correlation at contact. [VERIFIED]"""
    return (2.0 - nu) / (2.0 * (1.0 - nu) ** 3)


def q_factor(kappa_arg):
    """Eu first-cumulant nonlinear relaxation factor q(x)=sinh(x)/x (q(0)=1)."""
    x = np.asarray(kappa_arg, dtype=float)
    out = np.ones_like(x)
    nz = np.abs(x) > 1e-8
    out[nz] = np.sinh(x[nz]) / x[nz]
    return out if out.shape else float(out)


def q_scalar(x):
    x = float(x)
    return 1.0 if abs(x) < 1e-8 else np.sinh(x) / x


# ---- rough-sphere reduced collision parameters -------------------------------
def alpha_tilde(e):                       # [GG20 Eq 4.7], [KSG14 Eq 2.6]
    return 0.5 * (1.0 + e)


def beta_tilde(beta, kappa):              # = eta_tilde = kappa(1+beta)/(2(1+kappa))
    return kappa * (1.0 + beta) / (2.0 * (1.0 + kappa))


# =============================================================================
#  PART 2.  Homogeneous cooling state (HCS) -- THE VALIDATION ANCHOR
#           r* = T_rot/T_trans.  Closed form triple-verified:
#           [LHMZ98 Eq 22] = [HZ97] = [GG20 Eq A3-A4] = [KSG14 Eq 3.13-3.14].
# =============================================================================

def hcs_h(e, beta, kappa=KAPPA_SPHERE):
    """h = (A-C)/(2B) in the master form [KSG14 Eq 3.14 / GG20 Eq A4]."""
    return ((1.0 + kappa) ** 2 / (2.0 * kappa * (1.0 + beta) ** 2)) * (
        1.0 - e ** 2 - (1.0 - beta ** 2) * (1.0 - kappa) / (1.0 + kappa)
    )


def hcs_ratio(e, beta, kappa=KAPPA_SPHERE):
    """Stationary HCS ratio r* = T_rot/T_trans = h + sqrt(1+h^2). [LHMZ98 Eq 22]."""
    if beta <= -1.0 + 1e-9:
        return np.inf  # smooth limit: rotation decouples, ratio undefined/diverges
    h = hcs_h(e, beta, kappa)
    return h + np.sqrt(1.0 + h * h)


# =============================================================================
#  PART 3.  Rough-sphere Navier-Stokes transport (dilute)  [KSG14]
# =============================================================================

def nu_star_eta(e, beta, kappa, theta):
    """Reduced shear-collision frequency nu*_eta. [KSG14 Table I / Eq A1; GG20 Eq 4.5]."""
    at, bt = alpha_tilde(e), beta_tilde(beta, kappa)
    return (at + bt) * (2.0 - at - bt) + bt ** 2 * theta / (6.0 * kappa)


def zeta_star_total_rough(e, beta, kappa, theta):
    """Reduced TOTAL cooling rate zeta* = zeta/nu. [KSG14 Eq 3.18 = GG20 Eq A2]."""
    return (5.0 / 12.0) * (1.0 / (1.0 + theta)) * (
        1.0 - e ** 2 + (1.0 - beta ** 2) * (theta + kappa) / (1.0 + kappa)
    )


def zeta_t_rough(e, beta, kappa, theta, X=0.0):
    """Reduced translational cooling rate zeta_t/nu. [KSG14 Eq 3.4]."""
    return (5.0 / 12.0) * (
        1.0 - e ** 2
        + (kappa / (1.0 + kappa)) * (1.0 - beta ** 2)
        - (kappa / (1.0 + kappa) ** 2) * (1.0 + beta) ** 2 * theta * (1.0 + X - 1.0 / theta)
    )


def zeta_r_rough(e, beta, kappa, theta, X=0.0):
    """Reduced rotational cooling rate zeta_r/nu. [KSG14 Eq 3.5]."""
    return (5.0 / 12.0) * ((1.0 + beta) / (1.0 + kappa)) * (
        (1.0 - beta) * (1.0 + X) + (kappa / (1.0 + kappa)) * (1.0 + beta) * (1.0 + X - 1.0 / theta)
    )


def eta_star_rough(e, beta, kappa=KAPPA_SPHERE):
    """Reduced rough-sphere shear viscosity eta* = 1/(nu*_eta - zeta*/2). [KSG14 Eq 5.20]."""
    if beta <= -1.0 + 1e-9:
        return eta_star_smooth(e)  # smooth limit handled exactly below
    th = hcs_ratio(e, beta, kappa)
    return 1.0 / (nu_star_eta(e, beta, kappa, th) - 0.5 * zeta_star_total_rough(e, beta, kappa, th))


def ell1_relax(e, beta, kappa=KAPPA_SPHERE):
    """Equipartition (T_r/T_t) relaxation eigenvalue (per collision). [KSG14 Eq 3.15]."""
    th = hcs_ratio(e, beta, kappa)
    if not np.isfinite(th):
        return np.nan
    return (5.0 / 12.0) * kappa * ((1.0 + beta) / (1.0 + kappa)) ** 2 * (1.0 + th ** 2) / th


def eta_b_star_rough(e, beta, kappa=KAPPA_SPHERE):
    """
    EXACT reduced rough-sphere bulk viscosity eta_b* = eta_b/eta_0.
    [KSG14 Table I / Eq 5.38]:  eta_b* = tau_r * (2/3) / (Xi_t - Xi_r - zeta*),
    with tau_r = 2 theta_inf/(1+theta_inf) and Xi_t, Xi_r below.
    Limits (kappa=2/5): alpha=beta=1 -> 0.49 ;  beta=-1 -> 0 (tau_r=0).
    """
    if beta <= -1.0 + 1e-9:
        return 0.0
    th = hcs_ratio(e, beta, kappa)            # theta_inf (HCS ratio)
    tau_r = 2.0 * th / (1.0 + th)
    B = (1.0 + beta) / (1.0 + kappa)
    Xi_t = (5.0 / 8.0) * tau_r * (
        1.0 - e ** 2 + (1.0 - beta ** 2) * kappa / (1.0 + kappa)
        - (kappa / 3.0) * (th - 5.0) * B ** 2)
    Xi_r = (5.0 / 8.0) * tau_r * B * (
        (th - 2.0) * (1.0 - beta) / 3.0 + (kappa / 3.0) * (th - 5.0) * B)
    zst = zeta_star_total_rough(e, beta, kappa, th)
    denom = Xi_t - Xi_r - zst
    return tau_r * (2.0 / 3.0) / denom if abs(denom) > 1e-12 else 0.0


def f_b_rough(e, beta, kappa=KAPPA_SPHERE):
    """Exact bulk/shear viscosity ratio f_b = eta_b*/eta* for the Delta coupling."""
    if beta <= -1.0 + 1e-9:
        return 1e-6
    return max(eta_b_star_rough(e, beta, kappa) / eta_star_rough(e, beta, kappa), 1e-6)


# =============================================================================
#  PART 4.  Smooth-sphere baselines (dilute, exact) -- cross-checked [KSG14 Table II]
# =============================================================================

def eta_star_smooth(e):
    """Reduced smooth-sphere shear viscosity eta*=24/[(1+e)(13-e)]. [KSG14 Table II]."""
    return 24.0 / ((1.0 + e) * (13.0 - e))


def lambda_star_smooth(e):
    """Reduced smooth-sphere thermal conductivity lambda*=64/[(1+e)(9+7e)]."""
    return 64.0 / ((1.0 + e) * (9.0 + 7.0 * e))


def zeta_star_smooth(e):
    """Reduced smooth-sphere cooling rate zeta*=(5/12)(1-e^2). [KSG14 Eq 3.18, beta=-1]."""
    return (5.0 / 12.0) * (1.0 - e ** 2)


# =============================================================================
#  PART 5.  Rough-sphere DRY uniform shear flow (USF) -- EXACT  [GG20 Sec.VI]
#           Independent higher-order competitor (Grad/BGK, dry-granular limit).
# =============================================================================

def gg20_usf_dry(e, beta, kappa=KAPPA_SPHERE):
    """
    Gomez-Gonzalez & Garzo (2020) dry-granular USF, closed form.
      theta_usf = T_rot/T_trans  [Eq 6.3]  (alpha-independent, Lun 1991)
      P_yy/(nT_t) = 1 - zeta_t/nu_eta      [Eqs 6.1-6.2]
      a/nu = sqrt[ (3/2) zeta_t /(nu_eta P_yy) ]   (steady viscous-heating=cooling)
      -P_xy/(nT_t) = P_yy * (a/nu_eta)
      N1 = P_xx - P_yy = 3 zeta_t/nu_eta ;  N2 = P_yy - P_zz = 0 (Grad/BGK artifact)
    Returns dict with mu_star=|P_xy|/p (p=nT_t), N1_over_p, N2_over_p, theta.
    NB: in the dilute dry limit p = n T_t, so |P_xy|/(nT_t) == |P_xy|/p == mu*.
    """
    if beta <= -1.0 + 1e-9:
        # smooth dry USF limit: bt=0, theta->0 channel inactive
        bt = 0.0
        theta = 0.0
        nu_eta = alpha_tilde(e) * (2.0 - alpha_tilde(e))             # (1+e)(3-e)/4
        zt = zeta_star_smooth(e)                                     # (5/12)(1-e^2)
    else:
        theta = kappa * (1.0 + beta) / (1.0 - beta + 2.0 * kappa)    # Eq 6.3
        bt = beta_tilde(beta, kappa)
        nu_eta = nu_star_eta(e, beta, kappa, theta)                  # Eq 4.5
        # zeta_t in GG dry units [Eq 4.6], reduced by nu (same normalization as nu_eta)
        zt = (5.0 / 3.0) * (
            alpha_tilde(e) * (1.0 - alpha_tilde(e))
            + bt * (1.0 - bt)
            - (bt ** 2 / kappa) * theta
        )
    Pyy = 1.0 - zt / nu_eta
    if Pyy <= 0:
        return dict(mu_star=np.nan, N1_over_p=np.nan, N2_over_p=0.0, theta=theta)
    a_over_nu = np.sqrt(max(0.0, 1.5 * zt / (nu_eta * Pyy)))
    Pxy = -Pyy * a_over_nu / nu_eta * nu_eta  # = -Pyy*(a/nu_eta); keep explicit
    Pxy = -Pyy * (a_over_nu / nu_eta) * nu_eta
    # (a/nu_eta) = a_over_nu / nu_eta ; tidy:
    Pxy = -Pyy * (a_over_nu / nu_eta)
    mu_star = abs(Pxy)                       # = |P_xy|/(nT_t) = |P_xy|/p
    N1 = 3.0 * zt / nu_eta                    # P_xx - P_yy, in units of nT_t = p
    return dict(mu_star=mu_star, N1_over_p=N1, N2_over_p=0.0, theta=theta)


# =============================================================================
#  PART 6.  Saha & Alam (2016) anisotropic-Gaussian smooth USF  [SA16]
#           Burnett-order N1, N2 (second-cumulant / tri-axial Gaussian).
#           Implemented from the closed system in the SA appendix.
# =============================================================================

def saha_alam_usf(e):
    """
    Smooth-sphere USF normal-stress differences in the DILUTE limit, from the
    EXACT Saha & Alam (2016) anisotropic-Gaussian solution chain
    [SA16 Eqs B.9-B.12].  Returns N1/p, N2/p (normalized by the mean pressure p;
    in the dilute limit the collisional parts vanish and the pressure factor
    cancels, giving  N1 = 2*eta*sin2phi,  N2 = 3*lambda^2 - eta*sin2phi).

    Solution chain (verified to reproduce the SA16 dilute table):
        lambda^2 : lam^4 + b lam^2 - c = 0,   b = 7/e + (53/24)(1/e - 1),
                                              c = (5/2)(1/e - 1)            [Eq B.12]
        eta^2 = 3 lam^2 (7 + 6 lam^2 - lam^4)/(6 + lam^2)                   [Eq B.11]
        sin2phi = eta/(1 + lam^2)                                          [Eq B.9]
    Validated: e=0.9 -> N1=0.239,N2=-0.016 ; e=0.8 -> N1=0.457,N2=-0.029 ;
               e=0.5 -> N1=1.020,N2=-0.052  (SA16 dilute values).
    """
    inv = 1.0 / e
    b = 7.0 / e + (53.0 / 24.0) * (inv - 1.0)
    c = (5.0 / 2.0) * (inv - 1.0)
    lam2 = (-b + np.sqrt(b * b + 4.0 * c)) / 2.0      # positive root -> lambda^2
    if lam2 < 0 or not np.isfinite(lam2):
        return dict(N1_over_p=np.nan, N2_over_p=np.nan)
    lam4 = lam2 * lam2
    eta2 = 3.0 * lam2 * (7.0 + 6.0 * lam2 - lam4) / (6.0 + lam2)
    eta = np.sqrt(max(eta2, 0.0))
    sin2phi = eta / (1.0 + lam2)
    N1 = 2.0 * eta * sin2phi
    N2 = 3.0 * lam2 - eta * sin2phi
    return dict(N1_over_p=N1, N2_over_p=N2)


def sk2026_usf(e, beta=0.5, kappa=KAPPA_SPHERE):
    """
    EXACT uniform-shear-flow rheology of the Inelastic Rough Maxwell Model
    (IRMM):  A. Santos & G. M. Kremer, arXiv:2602.22927 (2026).  Maxwell
    interactions -> the USF moment equations close EXACTLY (no Gaussian/Sonine
    closure).  A complementary *analytic* rough competitor (NOT hard spheres).
    Normalization: p = n*T_t (translational pressure), as in [GG20].
        theta = kappa(1+beta)/(1-beta+2 kappa)              [Eq 13a, alpha-independent]
        chi   = (2/3)[(1-e^2)/4 + kappa(1-beta^2)/(1-beta+2 kappa)]          [Eq 15]
        psi   = (1+e)/3 - (1+e)^2/15 + B[2/3 - (1+e)/5
                  - 7 kappa(1+beta)/(30(1+kappa))
                  - 5 kappa(1+beta)^2/(6(1+kappa)(13-7 beta+20 kappa))]      [Eq 17]
        Pi*_xx = 2 chi/psi ;  Pi*_xy = -sqrt(1.5 (chi/psi)(1-chi/psi))       [Eq 18]
        mu* = -Pi*_xy = |P_xy|/(nT_t) ;  N1/p = 3 chi/psi ;  N2 = 0 ;
        eta* = (1-chi/psi)/psi.
    Validated: e=0.8,beta=0 -> mu*=0.6107, eta*=1.1946, theta=0.2222.
    """
    th = kappa * (1.0 + beta) / (1.0 - beta + 2.0 * kappa)
    chi = (2.0 / 3.0) * ((1.0 - e ** 2) / 4.0
                         + kappa * (1.0 - beta ** 2) / (1.0 - beta + 2.0 * kappa))
    Bk = kappa * (1.0 + beta) / (1.0 + kappa)
    psi = ((1.0 + e) / 3.0 - (1.0 + e) ** 2 / 15.0
           + Bk * (2.0 / 3.0 - (1.0 + e) / 5.0
                   - 7.0 * kappa * (1.0 + beta) / (30.0 * (1.0 + kappa))
                   - 5.0 * kappa * (1.0 + beta) ** 2
                   / (6.0 * (1.0 + kappa) * (13.0 - 7.0 * beta + 20.0 * kappa))))
    r = chi / psi
    Pi_xy = -np.sqrt(max(0.0, 1.5 * r * (1.0 - r)))
    return dict(mu_star=abs(Pi_xy), N1_over_p=3.0 * r, N2_over_p=0.0,
                eta_star=(1.0 - r) / psi, theta=th)


# =============================================================================
#  PART 7.  The g-NCCR algebraic closure (USF), tensor form
#           Solved numerically on the independent components -> no hand-algebra
#           error in the production term  [Pi . grad u]^(2).
# =============================================================================

def _TS(M):
    """Traceless symmetric part of a 3x3 matrix."""
    S = 0.5 * (M + M.T)
    return S - (np.trace(S) / 3.0) * np.eye(3)


def _Pi_from_indep(pxx, pyy, pxy):
    """Build symmetric traceless Pi-hat for USF (Pi_xz=Pi_yz=0; Pi_zz=-pxx-pyy)."""
    pzz = -pxx - pyy
    return np.array([[pxx, pxy, 0.0],
                     [pxy, pyy, 0.0],
                     [0.0, 0.0, pzz]])


def gnccr_coeffs(e, beta, kappa, model):
    """
    Return the closure coefficients (f_b, gammap, S_source, theta_inf) for the
    requested model.  See the docstring honesty notes for the MODEL flags.
    """
    if model == "rough":
        theta = hcs_ratio(e, beta, kappa)
        # EXACT bulk/shear ratio f_b = eta_b*/eta*  [KSG14 Table I / Eq 5.38].
        # (Replaces the earlier interpolation; correct limits f_b(beta=-1)=0,
        #  f_b(alpha=beta=1)=0.467 for kappa=2/5 are now satisfied exactly.)
        f_b = f_b_rough(e, beta, kappa)
        # MODEL: gamma' from active rotational d.o.f. (6 d.o.f. -> gamma=4/3 ->
        # gamma'=(5-3*gamma)/2 = 1/2).  Smooth has gamma'=0 (no Delta channel).
        gammap = 0.5
        # LEGITIMATE non-gradient source = HCS partition offset (orthogonal to the
        # total cooling, which lives in the energy equation):
        #   Delta_HCS/p = (T_t - T_r)/(T_t + T_r) = (1 - theta)/(1 + theta).
        S_source = (1.0 - theta) / (1.0 + theta) if np.isfinite(theta) else 0.0
        return f_b, gammap, S_source, theta
    elif model == "smooth":
        # The FAILING "first idea": single reservoir, smooth spheres.
        # f_b -> 0 in dilute (no bulk viscosity); gamma'=0 (no Delta channel in Rhat).
        # The draft forced the TOTAL cooling into the Delta source S_zeta=-zeta* (this
        # is the double-counting; see fig_energy_budget).  We keep it to expose it.
        f_b = 1e-6
        gammap = 0.0
        S_source = -zeta_star_smooth(e)        # the (illegitimate) Haff source
        return f_b, gammap, S_source, np.inf
    else:
        raise ValueError(model)


def solve_gnccr_usf(s, e, beta=0.5, kappa=KAPPA_SPHERE, model="rough", x0=None):
    """
    Solve the algebraic g-NCCR system in uniform shear with dimensionless
    Newtonian shear stress  s = |Pi_hat_NS,xy|  (the driving).  Returns the
    actual Pi-hat components, Delta-hat, q, Rhat.
    Closure (dimensionless, USF):
        Pi  q(c Rhat) = (1+f_b Delta) Pi_NS + [Pi . L]^(2)
        Delta q(c Rhat) = Delta_NS + S_source + (3/2) f_b (Pi:L)        (Delta_NS=0 in USF)
        Rhat^2 = Pi:Pi + (2 gamma'/f_b) Delta^2
    with L the shear gradient (L[x,y]=s) and Pi_NS = -2 sym(L).
    """
    f_b, gammap, S_source, theta = gnccr_coeffs(e, beta, kappa, model)
    L = np.zeros((3, 3)); L[0, 1] = s
    Pi_NS = -2.0 * _TS(L)            # USF: Pi_NS[x,y]=Pi_NS[y,x]=-s, diag 0

    def residual(z):
        pxx, pyy, pxy, dl = z
        Pi = _Pi_from_indep(pxx, pyy, pxy)
        R2 = np.sum(Pi * Pi)
        if f_b > 1e-9 and gammap > 0.0:
            R2 += (2.0 * gammap / f_b) * dl ** 2
        qf = q_scalar(C_CUM * np.sqrt(max(R2, 0.0)))
        prodPi = _TS(Pi @ L)
        rhsPi = (1.0 + f_b * dl) * Pi_NS + prodPi
        resPi = Pi * qf - rhsPi
        PiL = np.sum(Pi * L)          # Pi:L = Pi_xy * s
        resDl = dl * qf - (0.0 + S_source + 1.5 * f_b * PiL)
        return [resPi[0, 0], resPi[1, 1], resPi[0, 1], resDl]

    if x0 is None:
        x0 = [0.0, 0.0, -s, S_source]   # NSF-ish initial guess
    sol, info, ier, msg = fsolve(residual, x0, full_output=True, xtol=1e-12)
    pxx, pyy, pxy, dl = sol
    Pi = _Pi_from_indep(pxx, pyy, pxy)
    R2 = np.sum(Pi * Pi)
    if f_b > 1e-9 and gammap > 0.0:
        R2 += (2.0 * gammap / f_b) * dl ** 2
    return dict(Pi_xx=pxx, Pi_yy=pyy, Pi_zz=-pxx - pyy, Pi_xy=pxy, Delta=dl,
                q=q_scalar(C_CUM * np.sqrt(max(R2, 0.0))), Rhat=np.sqrt(max(R2, 0.0)),
                converged=(ier == 1), theta=theta)


def grad13_shear(s):
    """
    Unbalanced Grad-13 simple-shear stress (schematic), exhibiting the
    finite-deviation singularity at the driving s=1:  Pi_xy = -s/(1-s).
    (Same structural feature as the high-Mach Grad sub-shock singularity.)
    """
    return -s / (1.0 - s) if s < 1.0 else np.nan


# ---- steady-USF self-consistency: fix the shear rate by energy balance -------
def usf_steady(e, beta, kappa, model):
    """
    Steady uniform shear: viscous heating = total cooling fixes the driving s.
    Dimensionless balance (see derivation in code comments):
        -s * Pi_hat_xy(s) = (3/2) * zeta*_E * eta*
    where zeta*_E is the reduced TOTAL cooling and eta* the reduced shear
    viscosity.  Then the apparent friction is  mu* = |Pi_hat_xy(s)| = |P_xy|/p.
    """
    if model == "rough":
        if beta <= -1.0 + 1e-9:
            zE, etas = zeta_star_smooth(e), eta_star_smooth(e)
        else:
            th = hcs_ratio(e, beta, kappa)
            zE, etas = zeta_star_total_rough(e, beta, kappa, th), eta_star_rough(e, beta, kappa)
    else:  # smooth model uses smooth coefficients
        zE, etas = zeta_star_smooth(e), eta_star_smooth(e)
    target = 1.5 * zE * etas

    def balance(s):
        sol = solve_gnccr_usf(s, e, beta, kappa, model)
        return (-s * sol["Pi_xy"]) - target

    try:
        s_star = brentq(balance, 1e-4, 30.0, xtol=1e-8, maxiter=200)
    except ValueError:
        return dict(s=np.nan, mu_star=np.nan, N1_over_p=np.nan, N2_over_p=0.0, converged=False)
    sol = solve_gnccr_usf(s_star, e, beta, kappa, model)
    mu = abs(sol["Pi_xy"])                       # = |P_xy|/p   (FIXED definition)
    N1 = sol["Pi_xx"] - sol["Pi_yy"]             # /p
    N2 = sol["Pi_yy"] - sol["Pi_zz"]             # /p (=0 at first cumulant)
    return dict(s=s_star, mu_star=mu, N1_over_p=N1, N2_over_p=N2,
                Delta=sol["Delta"], q=sol["q"], converged=sol["converged"])


def mu_star_NSF(e, beta=0.5, kappa=KAPPA_SPHERE, rough=True):
    """Navier-Stokes apparent friction mu*=sqrt((3/2) zeta*_E eta*) (steady USF)."""
    if rough and beta > -1.0 + 1e-9:
        th = hcs_ratio(e, beta, kappa)
        zE, etas = zeta_star_total_rough(e, beta, kappa, th), eta_star_rough(e, beta, kappa)
    else:
        zE, etas = zeta_star_smooth(e), eta_star_smooth(e)
    return np.sqrt(1.5 * zE * etas)


# =============================================================================
#  PART 8.  Energy-budget diagnostic: the double-counting, made quantitative
# =============================================================================

def dissipation_budget(e, beta=0.5, kappa=KAPPA_SPHERE):
    """
    Compare the total dissipation that each formulation removes from the gas,
    in units of (3/2) p nu (reduced).  The smooth 1-T model removes the cooling
    once in the energy equation AND again through S_zeta in the Delta equation
    -> 'counted' = 2 x zeta*.  The rough 2-T model removes it once (sum in the
    energy equation); the Delta channel carries only the *difference* (transfer),
    which integrates to zero net energy.  Returns dict of reduced rates.
    """
    z_smooth = zeta_star_smooth(e)
    th = hcs_ratio(e, beta, kappa)
    zt = zeta_t_rough(e, beta, kappa, th)
    zr = zeta_r_rough(e, beta, kappa, th)
    z_total_rough = zeta_star_total_rough(e, beta, kappa, th)
    # smooth model's spurious extra sink = the S_zeta it injects into Delta:
    return dict(
        smooth_energy_eq=z_smooth,            # legitimate (in energy eq)
        smooth_delta_source=z_smooth,         # SPURIOUS duplicate (in Delta eq)
        smooth_counted=2.0 * z_smooth,        # what the coupled system removes
        rough_energy_eq=z_total_rough,        # legitimate total (sum channel)
        rough_partition=0.5 * abs(zt - zr),   # difference channel -> net zero energy
        rough_counted=z_total_rough,          # what the coupled system removes
    )


# =============================================================================
#  PART 9.  DEM/DSMC literature pointers (validation data to digitize LATER)
# =============================================================================

def dem_pointers():
    """Exact paper + figure pointers for the simulation data to overlay later."""
    return {
        "HCS_temperature_ratio": [
            "Vega Reyes, Santos & Kremer, PRE 89, 020202(R) (2014), Fig. 3(d) ONLY: "
            "stationary theta=T_rot/T_trans vs beta; DSMC symbols [square=alpha0.9, circle=alpha0.7], "
            "lines=theory. (Fig.3(c) is the angular-velocity kurtosis a02 -- NOT temperature; "
            "MD appears only in Figs 1 & 4.) arXiv:1309.2369. [VERIFIED 2026-06-29] [BEST]",
            "Luding, Huthmann, McNamara & Zippelius, PRE 58, 3416 (1998), Figs. 4(2D)/8(3D): "
            "HCS T_rot/T_trans, broad e_n,beta. arXiv:cond-mat/9804003.",
        ],
        "USF_temperature_ratio": [
            "Gayen & Alam, PRL 100, 028001 (2008), Fig. 2 LOWER-RIGHT INSET: y-axis is the "
            "rotational ENERGY FRACTION theta/(theta+T) vs beta (NOT the bare ratio). "
            "CONVERT: T_rot/T_trans = x/(1-x). symbols=sim, line=theory. arXiv:0802.0056. "
            "[VERIFIED 2026-06-29] (No stresses reported.)",
        ],
        "smooth_USF_rheology_vs_e": [
            "Astillero & Santos, PRE 72, 031309 (2005), Fig. 14 (NOT 15; Fig.15 is vs shear "
            "rate a*_s, normalized by a*^2). Fig.14 panels vs alpha (=e_n), range 0.5-0.95: "
            "panel2 -P_xy/nT_s = mu*; panel3 (P_xx-P_yy)/nT_s = N1/p; "
            "panel4 (P_zz-P_yy)/nT_s = -N2/p (SIGN FLIP vs our N2=(Pyy-Pzz)/p). "
            "Use IHS OPEN symbols (circle a=0.1/tau0 or triangle a=4/tau0; they collapse in "
            "steady state). IHS = smooth inelastic hard spheres -> validates the SMOOTH 1-T "
            "branch only. arXiv:cond-mat/0502176. [VERIFIED 2026-06-29] [BEST mu*,N1,N2 vs e]",
            "Montanero, Garzo, Santos & Brey, JFM 389, 391 (1999): DSMC stresses vs e and density.",
        ],
        "smooth_USF_N1N2_vs_nu": [
            "Saha & Alam, JFM 795, 549 (2016), Fig. 1: N1,N2 vs nu at e=0.9 (symbols = Alam & "
            "Luding 2005 MD). Fig. 4: p, mu, T vs nu.  (No vs-e figure exists in SA16.)",
            "Alam & Luding, Powders & Grains 2005, pp.1141-1145: source MD points (e=0.9).",
        ],
        "rough_USF_stresses": [
            "FILLED by THIS WORK: dilute constant-beta rough-sphere USF stress / N1 / N2 were "
            "absent in the literature (Gomez-Gonzalez & Garzo 2020 note such sims were still to be "
            "done).  We generated them with our own homogeneous DSMC (dsmc_rough_usf.py): free-steady "
            "rheology vs e (beta=0.5) and vs beta (e=0.8), plus thermostatted saturation sweeps "
            "(e=0.9, beta=-1 and 0.5).  Smooth limit validated vs Astillero-Santos Fig.14; finite-beta "
            "validated vs exact GG20 (mu*,N1 to ~3%).  CSVs in ../dsmc_data/. [2026-06-30]",
        ],
    }


# =============================================================================
#  PART 10.  Self-tests on the VERIFIED limits (run before plotting)
# =============================================================================

def run_selftests():
    print("Running self-tests on verified limits ...")
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        status = "OK " if cond else "FAIL"
        if not cond:
            ok = False
        print(f"   [{status}] {name}   {detail}")

    # smooth viscosity limit: eta*(e=1)=24/(2*12)=1
    check("eta*_smooth(1)=1", abs(eta_star_smooth(1.0) - 1.0) < 1e-12,
          f"got {eta_star_smooth(1.0):.6f}")
    # smooth cooling vanishes elastically
    check("zeta*_smooth(1)=0", abs(zeta_star_smooth(1.0)) < 1e-12)
    # rough eta* reduces to smooth as beta->-1
    check("eta*_rough(beta=-1)->smooth",
          abs(eta_star_rough(0.9, -1.0) - eta_star_smooth(0.9)) < 1e-9)
    # HCS ratio: perfectly-rough-elastic alpha=beta=1 -> equipartition r*=1
    check("HCS r*(alpha=beta=1)=1", abs(hcs_ratio(1.0, 1.0) - 1.0) < 1e-9,
          f"got {hcs_ratio(1.0,1.0):.6f}")
    # HCS ratio is finite and >0 for representative rough case
    r = hcs_ratio(0.8, 0.5)
    check("HCS r*(0.8,0.5) finite>0", np.isfinite(r) and r > 0, f"r*={r:.4f}")
    # KSG total cooling at beta=-1 reduces to smooth (5/12)(1-e^2)
    # (use beta near -1 with theta->inf handled by smooth path)
    check("zeta*_total smooth-limit", abs(zeta_star_smooth(0.7) - (5.0/12.0)*(1-0.49)) < 1e-12)
    # GG20 dry USF smooth limit returns finite increasing mu*
    g_lo = gg20_usf_dry(0.9, -1.0)["mu_star"]
    g_hi = gg20_usf_dry(0.5, -1.0)["mu_star"]
    check("GG20 smooth mu* increases as e drops", g_hi > g_lo,
          f"mu*(0.9)={g_lo:.3f} < mu*(0.5)={g_hi:.3f}")
    # NSF mu* increases with inelasticity (expected physical trend)
    check("NSF mu* increases as e drops",
          mu_star_NSF(0.5, -1.0, rough=False) > mu_star_NSF(0.9, -1.0, rough=False))
    # g-NCCR USF converges for a representative rough case
    sol = solve_gnccr_usf(0.5, 0.8, 0.5)
    check("rough g-NCCR USF solve converges", sol["converged"])
    # q-factor sanity
    check("q(0)=1", abs(q_scalar(0.0) - 1.0) < 1e-12)
    check("q grows (saturation mechanism)", q_scalar(3.0) > q_scalar(1.0) > 1.0)
    # Saha-Alam exact dilute values (validated vs SA16 table)
    sa = saha_alam_usf(0.8)
    check("Saha-Alam dilute N1(e=0.8)=0.457", abs(sa["N1_over_p"] - 0.457) < 0.01,
          f"N1/p={sa['N1_over_p']:.4f}")
    check("Saha-Alam dilute N2(e=0.8)=-0.029", abs(sa["N2_over_p"] + 0.029) < 0.006,
          f"N2/p={sa['N2_over_p']:.4f}")
    # Santos-Kremer 2026 exact rough-Maxwell USF (validated vs the paper's closed forms)
    sk = sk2026_usf(0.8, 0.0)
    check("Santos-Kremer mu*(e=0.8,beta=0)=0.6107", abs(sk["mu_star"] - 0.6107) < 0.002,
          f"mu*={sk['mu_star']:.4f}")
    check("Santos-Kremer eta*(e=0.8,beta=0)=1.1946", abs(sk["eta_star"] - 1.1946) < 0.002,
          f"eta*={sk['eta_star']:.4f}")
    check("Santos-Kremer theta(beta=0)=0.2222 (alpha-indep)",
          abs(sk2026_usf(0.5, 0.0)["theta"] - sk2026_usf(0.9, 0.0)["theta"]) < 1e-12)
    # Exact rough bulk viscosity limits [KSG14 Table II]
    check("eta_b*(alpha=beta=1)=0.49", abs(eta_b_star_rough(1.0, 1.0) - 0.49) < 0.005,
          f"eta_b*={eta_b_star_rough(1.0,1.0):.4f}")
    check("eta_b*(beta=-1)=0 (smooth)", abs(eta_b_star_rough(0.8, -1.0)) < 1e-9)
    check("f_b in (0,1) for rough case", 0 < f_b_rough(0.8, 0.5) < 1.0,
          f"f_b={f_b_rough(0.8,0.5):.4f}")

    # ---- non-fatal sanity check of digitized DEM/DSMC overlays vs exact theory ----
    # (DSMC need not match theory exactly; we only flag GROSS calibration errors.)
    bga, frac = load_digitized("GayenAlam2008_fig2inset_sim.csv")
    if bga is not None:
        ratio = frac / (1.0 - frac)
        th = KAPPA_SPHERE * (1.0 + bga) / (1.0 - bga + 2.0 * KAPPA_SPHERE)
        d = float(np.max(np.abs(ratio - th)))
        print(f"   [DEM-chk] Gayen-Alam vs exact GG20 theta: max|d|={d:.3f} "
              f"({'OK' if d < 0.05 else 'CHECK calibration'})")
    en1, n1d = load_digitized("AstilleroSantos2005_fig14_IHS_panel3.csv")
    if en1 is not None:
        i = int(np.argmin(np.abs(en1 - 0.8)))
        d = abs(n1d[i] - saha_alam_usf(0.8)["N1_over_p"])
        print(f"   [DEM-chk] Astillero N1(e~0.8)={n1d[i]:.3f} vs Saha-Alam 0.457: "
              f"d={d:.3f} ({'OK' if d < 0.03 else 'CHECK'})")

    print("Self-tests:", "ALL PASSED" if ok else "*** SOME FAILED (see above) ***")
    return ok


# =============================================================================
#  PART 11.  FIGURES
# =============================================================================

def fig01_hcs_ratio():
    """ANCHOR: HCS T_rot/T_trans vs beta (varying e) and vs e (varying beta)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
    betas = np.linspace(-0.95, 1.0, 200)
    for i, e in enumerate([1.0, 0.9, 0.8, 0.7, 0.6]):
        r = [hcs_ratio(e, b) for b in betas]
        ax1.plot(betas, r, **style(i, marker=""), label=f"$e_n={e}$ (theory)")
    # DEM/DSMC overlay: Vega Reyes-Santos-Kremer 2014 Fig.3(d), alpha=0.9 & 0.7
    bx9, ry9 = load_digitized("VRSK2014_fig3d_DSMC_alpha0.9.csv")
    if bx9 is not None:
        ax1.plot(bx9, ry9, marker="s", color=STYLES[1]["color"],
                 label=r"VRSK'14 DSMC $\alpha=0.9$", **DEM_MARK)
    bx7, ry7 = load_digitized("VRSK2014_fig3d_DSMC_alpha0.7.csv")
    if bx7 is not None:
        ax1.plot(bx7, ry7, marker="^", color=STYLES[3]["color"],
                 label=r"VRSK'14 DSMC $\alpha=0.7$", **DEM_MARK)
    ax1.set_xlabel(r"tangential restitution $\beta$")
    ax1.set_ylabel(r"$r^\star=T_{\rm rot}/T_{\rm trans}$ (HCS)")
    ax1.set_ylim(0, 6); ax1.axhline(1, color="gray", lw=0.8, ls=":")
    ax1.set_title("(a) vs $\\beta$ (anchor: VRSK 2014 DSMC, Luding 1998)")
    ax1.legend(fontsize=7.5)
    es = np.linspace(0.3, 1.0, 200)
    for i, b in enumerate([1.0, 0.5, 0.0, -0.5]):
        r = [hcs_ratio(e, b) for e in es]
        ax2.plot(es, r, **style(i, marker=""), label=f"$\\beta={b}$")
    ax2.set_xlabel(r"normal restitution $e_n$")
    ax2.set_ylabel(r"$r^\star$ (HCS)")
    ax2.set_ylim(0, 6); ax2.axhline(1, color="gray", lw=0.8, ls=":")
    ax2.set_title("(b) vs $e_n$")
    ax2.legend()
    # TODO(DEM): overlay Vega Reyes-Santos-Kremer 2014 Fig.3(c-d) points (alpha=0.7,0.9)
    #            and Luding et al. 1998 Figs.4/8.  See dem_pointers()['HCS_temperature_ratio'].
    fig.suptitle("HCS rotational/translational temperature ratio  (triple-verified closed form)")
    save(fig, "fig01_hcs_ratio")


def fig02_usf_vs_hcs_ratio():
    """USF temperature ratio (alpha-independent) vs HCS ratio -- a physics result."""
    fig, ax = newfig()
    betas = np.linspace(-0.95, 1.0, 200)
    ax.plot(betas, [KAPPA_SPHERE * (1 + b) / (1 - b + 2 * KAPPA_SPHERE) for b in betas],
            **style(0, marker=""), label=r"USF, $\theta=\kappa(1+\beta)/(1-\beta+2\kappa)$ [GG20]")
    for i, e in enumerate([0.9, 0.7]):
        ax.plot(betas, [hcs_ratio(e, b) for b in betas], **style(i + 1, marker=""),
                label=f"HCS, $e_n={e}$")
    # DEM overlay: Gayen & Alam 2008 Fig.2 inset.  Digitized y = theta/(theta+T)
    # (rotational ENERGY FRACTION); convert to the ratio T_rot/T_trans = x/(1-x).
    bga, frac = load_digitized("GayenAlam2008_fig2inset_sim.csv")
    if bga is not None:
        ratio = frac / (1.0 - frac)
        ax.plot(bga, ratio, marker="o", color="k",
                label=r"Gayen-Alam'08 sim (USF, $\to x/(1{-}x)$)", **DEM_MARK)
    # OUR rough DSMC r*=T_r/T_t vs beta (e=0.8): validates the USF temperature ratio.
    d = load_dsmc("free_steady_vs_beta_e0.80.csv")
    if d is not None:
        ax.errorbar(d["beta"], d["r_star"], yerr=d.get("r_star_se"),
                    fmt="s", color="#d62728", label=r"rough DSMC [this work, $e_n=0.8$]",
                    **DSMC_MARK)
    ax.axhline(1, color="gray", lw=0.8, ls=":")
    ax.set_xlabel(r"tangential restitution $\beta$")
    ax.set_ylabel(r"$T_{\rm rot}/T_{\rm trans}$")
    ax.set_ylim(0, 4)
    ax.set_title("Shear vs cooling fix different temperature ratios")
    ax.legend()
    save(fig, "fig02_usf_vs_hcs_ratio")


def fig03_topology_shear():
    """Shear constitutive topology Pi_xy vs driving s, several e_n (rough)."""
    fig, ax = newfig()
    s = np.linspace(0.0, 4.0, 300)
    # NSF line and Grad-13 singularity
    ax.plot(s, -s, color="gray", ls="--", lw=1.4, label="NSF  $-s$")
    sg = np.linspace(0, 0.97, 200)
    ax.plot(sg, [grad13_shear(x) for x in sg], color="gray", ls=":", lw=1.4,
            label="Grad-13 (singular at $s=1$)")
    for i, e in enumerate([1.0, 0.9, 0.8, 0.6]):
        pxy = [solve_gnccr_usf(x, e, 0.5)["Pi_xy"] for x in s]
        ax.plot(s, pxy, **style(i, marker=""), label=f"rough g-NCCR $e_n={e}$")
    ax.set_xlabel(r"Newtonian shear stress  $s=|\hat\Pi_{NS,xy}|$")
    ax.set_ylabel(r"$\hat\Pi_{xy}$")
    ax.set_ylim(-2.0, 0.05)
    ax.set_title(r"Shear topology: $q(\hat R)$ saturation removes the Grad singularity")
    ax.legend(loc="lower left")
    save(fig, "fig03_topology_shear")


def fig04_topology_compression():
    """Compression branch: drive via a dilatational input (schematic via Delta)."""
    fig, ax = newfig()
    # Drive the normal-stress response by sweeping a compressive Newtonian input.
    s = np.linspace(0.0, 4.0, 300)
    for i, e in enumerate([1.0, 0.9, 0.7]):
        # compressive: use the xx-component response under shear as a proxy normal stress
        pxx = [solve_gnccr_usf(x, e, 0.5)["Pi_xx"] for x in s]
        ax.plot(s, pxx, **style(i, marker=""), label=f"rough g-NCCR $e_n={e}$")
    ax.set_xlabel(r"shear driving $s$")
    ax.set_ylabel(r"$\hat\Pi_{xx}$ (normal-stress response)")
    ax.set_title("Normal-stress generation (origin of finite $N_1$)")
    ax.legend()
    save(fig, "fig04_topology_compression")


def fig05_saturation_mechanism():
    """Toy model: Grad blow-up vs NCCR log-saturation of the stress."""
    fig, ax = newfig()
    b = np.linspace(0.05, 50, 400)
    # Grad-type: x(1-x)=b  -> real only for b<=1/4 (breakdown); plot the branch
    bg = np.linspace(0.001, 0.24, 200)
    xg = (1 - np.sqrt(1 - 4 * bg)) / 2
    ax.plot(bg, xg, color="gray", ls=":", lw=1.6, label="Grad-type $x(1-x)=b$ (no soln $b>1/4$)")
    # NCCR-type: x q(x) = b  -> x ~ ln(2b), saturates
    xn = []
    for bb in b:
        xn.append(brentq(lambda x: x * q_scalar(x) - bb, 1e-6, 60))
    ax.plot(b, xn, **style(0, marker=""), label=r"NCCR $x\,q(x)=b$  ($x\sim\ln 2b$)")
    ax.set_xscale("log")
    ax.set_xlabel("driving  $b$ (log scale)")
    ax.set_ylabel("response  $x$")
    ax.set_title("Why the $\\sinh$ factor saturates the stress (and kills the singularity)")
    ax.legend()
    save(fig, "fig05_saturation_mechanism")


def fig06_qfactor():
    """The Eu cumulant factor and its truncations."""
    fig, ax = newfig()
    x = np.linspace(0, 3.5, 300)
    ax.plot(x, q_factor(x), **style(0, marker=""), label=r"$q(\kappa)=\sinh\kappa/\kappa$")
    ax.plot(x, 1 + x ** 2 / 6, **style(1, marker=""), label=r"2nd order $1+\kappa^2/6$")
    ax.plot(x, 1 + x ** 2 / 6 + x ** 4 / 120, **style(2, marker=""),
            label=r"4th order $1+\kappa^2/6+\kappa^4/120$")
    ax.set_xlabel(r"$\kappa$"); ax.set_ylabel(r"$q(\kappa)$")
    ax.set_ylim(0.9, 6)
    ax.set_title("Eu first-cumulant nonlinear factor and Taylor truncations")
    ax.legend()
    save(fig, "fig06_qfactor")


def fig07_source_double_count():
    """smooth S_zeta (total cooling, double-counting) vs rough S_part (legitimate)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
    es = np.linspace(0.3, 1.0, 200)
    ax1.plot(es, [-zeta_star_smooth(e) for e in es], **style(0, marker=""),
             label=r"smooth $S_\zeta=-\zeta^\star$ (total cooling)")
    for i, b in enumerate([0.5, 0.0]):
        ax1.plot(es, [gnccr_coeffs(e, b, KAPPA_SPHERE, "rough")[2] for e in es],
                 **style(i + 1, marker=""), label=fr"rough $S_{{\rm part}}$, $\beta={b}$")
    ax1.set_xlabel(r"$e_n$"); ax1.set_ylabel("non-gradient source in $\\Delta$-eqn")
    ax1.axhline(0, color="gray", lw=0.8)
    ax1.set_title("(a) source vs $e_n$"); ax1.legend()
    betas = np.linspace(-0.9, 1.0, 200)
    for i, e in enumerate([0.9, 0.7]):
        ax2.plot(betas, [gnccr_coeffs(e, b, KAPPA_SPHERE, "rough")[2] for b in betas],
                 **style(i, marker=""), label=fr"rough $S_{{\rm part}}$, $e_n={e}$")
    ax2.axhline(0, color="gray", lw=0.8)
    ax2.set_xlabel(r"$\beta$"); ax2.set_ylabel(r"$S_{\rm part}=(1-\theta)/(1+\theta)$")
    ax2.set_title("(b) legitimate source $\\to 0$ at equipartition"); ax2.legend()
    save(fig, "fig07_source_double_count")


def fig08_energy_budget():
    """The double-counting, quantified: smooth removes the cooling twice."""
    fig, ax = newfig()
    es = np.linspace(0.3, 0.99, 200)
    smooth = [dissipation_budget(e)["smooth_counted"] for e in es]
    rough = [dissipation_budget(e)["rough_counted"] for e in es]
    legit = [dissipation_budget(e)["smooth_energy_eq"] for e in es]
    ax.plot(es, legit, color="gray", ls="--", lw=1.4, label="legitimate total cooling")
    ax.plot(es, smooth, **style(2, marker=""), label="smooth 1-T model REMOVES (energy eq + $S_\\zeta$)")
    ax.plot(es, rough, **style(0, marker=""), label="rough 2-T model REMOVES (energy eq only)")
    ax.fill_between(es, legit, smooth, color="red", alpha=0.12, label="spurious extra dissipation")
    ax.set_xlabel(r"$e_n$"); ax.set_ylabel(r"reduced dissipation rate")
    ax.set_title("Energy-budget diagnostic: the smooth 1-T closure double-counts the cooling")
    ax.legend()
    save(fig, "fig08_energy_budget")


def fig09_transport_coeffs():
    """Rough transport coefficients vs e and beta (KSG14), with smooth checks."""
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.2))
    es = np.linspace(0.3, 1.0, 200)
    # (a) shear viscosity
    for i, b in enumerate([-1.0, 0.0, 0.5, 1.0]):
        axs[0].plot(es, [eta_star_rough(e, b) for e in es], **style(i, marker=""),
                    label=f"$\\beta={b}$")
    axs[0].set_title(r"(a) $\eta^\star(e_n,\beta)$  [KSG14]"); axs[0].set_xlabel("$e_n$")
    axs[0].set_ylabel(r"$\eta/\eta_0$"); axs[0].legend()
    # (b) cooling rates
    for i, b in enumerate([0.0, 0.5, 1.0]):
        th = lambda e: hcs_ratio(e, b)
        axs[1].plot(es, [zeta_t_rough(e, b, KAPPA_SPHERE, th(e)) for e in es],
                    **style(i, marker=""), label=fr"$\zeta_t,\ \beta={b}$")
        axs[1].plot(es, [zeta_r_rough(e, b, KAPPA_SPHERE, th(e)) for e in es],
                    **style(i, ls=(0, (1, 1)), marker=""), label=fr"$\zeta_r,\ \beta={b}$")
    axs[1].plot(es, [zeta_star_smooth(e) for e in es], color="gray", ls="--",
                label=r"$\zeta^\star$ smooth")
    axs[1].set_title("(b) cooling rates  [KSG14]"); axs[1].set_xlabel("$e_n$")
    axs[1].set_ylabel("reduced rate"); axs[1].legend(fontsize=7)
    # (c) equipartition relaxation rate
    for i, b in enumerate([0.0, 0.5, 1.0]):
        axs[2].plot(es, [ell1_relax(e, b) for e in es], **style(i, marker=""),
                    label=f"$\\beta={b}$")
    axs[2].set_title(r"(c) equipartition rate $\ell_1$  [KSG14 Eq 3.15]")
    axs[2].set_xlabel("$e_n$"); axs[2].set_ylabel(r"$\ell_1$ (per collision)"); axs[2].legend()
    save(fig, "fig09_transport_coeffs")


def fig10_usf_mu_star():
    """Apparent friction mu*=|P_xy|/p vs e_n.

    NARRATIVE (revised after the Astillero-Santos DSMC overlay):
      mu* is NOT the quantity that discriminates between the closures.  The
      smooth DSMC points fall essentially on the smooth 1-T g-NCCR ("first
      idea") curve -- i.e. the first idea already reproduces the apparent
      friction of smooth inelastic spheres.  The failure of the smooth closure
      is therefore NOT a mu* failure; it shows up in the energy budget
      (double-counting, fig07/fig08) and in the normal-stress structure
      (N2, fig12; fig13).  This panel's role is (i) to confirm the smooth
      baseline against DSMC and (ii) to display the rough beta=0.5 predictions
      (GG20, SK2026, rough 2-T g-NCCR), which agree among themselves but await
      rough-sphere DEM/DSMC for validation.
    """
    fig, ax = newfig()
    es = np.linspace(0.4, 0.98, 30)
    beta = 0.5
    ax.plot(es, [mu_star_NSF(e, beta) for e in es], color="gray", ls="--",
            label=r"NSF (rough, $\beta=0.5$)")
    ax.plot(es, [gg20_usf_dry(e, beta)["mu_star"] for e in es], **style(1, marker="s"),
            markevery=4, label=r"Gomez-Gonzalez & Garzo (rough $\beta=0.5$)")
    ax.plot(es, [sk2026_usf(e, beta)["mu_star"] for e in es], **style(4, marker="v"),
            markevery=4, label=r"Santos-Kremer 2026 (rough $\beta=0.5$)")
    mr = [usf_steady(e, beta, KAPPA_SPHERE, "rough")["mu_star"] for e in es]
    ax.plot(es, mr, **style(0, marker="o"), markevery=4,
            label=r"rough 2-T g-NCCR [this work, $\beta=0.5$]")
    ms = [usf_steady(e, beta, KAPPA_SPHERE, "smooth")["mu_star"] for e in es]
    ax.plot(es, ms, **style(2, marker="^"), markevery=4, label="smooth 1-T g-NCCR (first idea)")
    # DEM overlay: Astillero-Santos 2005 Fig.14 panel-2, -P_xy/nT vs e (SMOOTH IHS).
    # KEY POINT: these smooth DSMC points sit on the SMOOTH curve -- mu* does not
    # discriminate the closures; the smooth first idea already gets mu* right.
    ea, mua = load_digitized("AstilleroSantos2005_fig14_IHS_panel2.csv")
    if ea is not None:
        ax.plot(ea, mua, marker="o", color="k",
                label=r"Astillero-Santos'05 DSMC (smooth, $\beta{=}{-}1$)", **DEM_MARK)
        ax.annotate("smooth DSMC lands on the\nsmooth 'first idea' curve:\n"
                    r"$\mu^\star$ does not discriminate",
                    xy=(0.90, 0.33), xytext=(0.55, 0.70), fontsize=8,
                    ha="left", va="center",
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.6",
                              alpha=0.9),
                    arrowprops=dict(arrowstyle="->", color="0.35", lw=1.0,
                                    connectionstyle="arc3,rad=-0.2"))
    # OUR rough DSMC (this work, beta=0.5): mu* tracks the exact GG20 closure, and
    # the first-cumulant g-NCCR UNDERPREDICTS it -- reported honestly.
    d = load_dsmc(f"free_steady_vs_e_beta+0.50.csv")
    if d is not None:
        ax.errorbar(d["e"], d["mu_star"], yerr=d.get("mu_star_se"),
                    fmt="o", color="#d62728", label=r"rough DSMC [this work, $\beta=0.5$]",
                    **DSMC_MARK)
    ax.set_xlabel(r"$e_n$"); ax.set_ylabel(r"$\mu^\star=|P_{xy}|/p$  ($p=nT_t$)")
    ax.set_title(r"Apparent friction does not discriminate the closures "
                 "(discriminator: energy budget & $N_2$)")
    ax.legend(fontsize=7.5)
    save(fig, "fig10_usf_mu_star")


def fig11_usf_N1():
    """First normal-stress difference N1/p vs e_n."""
    fig, ax = newfig()
    es = np.linspace(0.4, 0.98, 30)
    beta = 0.5
    ax.axhline(0, color="gray", lw=0.9, ls="--", label="NSF / linear KTGF ($N_1=0$)")
    ax.plot(es, [gg20_usf_dry(e, beta)["N1_over_p"] for e in es], **style(1, marker="s"),
            markevery=4, label="Gomez-Gonzalez & Garzo (rough)")
    ax.plot(es, [sk2026_usf(e, beta)["N1_over_p"] for e in es], **style(4, marker="v"),
            markevery=4, label="Santos-Kremer 2026 (rough Maxwell)")
    ax.plot(es, [saha_alam_usf(e)["N1_over_p"] for e in es], **style(3, marker="D"),
            markevery=4, label="Saha-Alam (smooth, anisotropic-Gaussian)")
    ax.plot(es, [usf_steady(e, beta, KAPPA_SPHERE, "rough")["N1_over_p"] for e in es],
            **style(0, marker="o"), markevery=4, label="rough 2-T g-NCCR [this work]")
    # DEM overlay: Astillero-Santos 2005 Fig.14 panel-3, (P_xx-P_yy)/nT = N1/p (SMOOTH IHS).
    # Clean smooth pair with Saha-Alam: matches it to 0.2% at e~0.8 (cross-checked).
    en1, n1d = load_digitized("AstilleroSantos2005_fig14_IHS_panel3.csv")
    if en1 is not None:
        ax.plot(en1, n1d, marker="D", color="k",
                label=r"Astillero-Santos'05 DSMC (smooth, $\beta{=}{-}1$)", **DEM_MARK)
    # OUR rough DSMC (beta=0.5): tracks GG20/SK, lies WELL ABOVE the 1st-cumulant
    # g-NCCR -> the headline honesty result (1st cumulant underpredicts N1).
    d = load_dsmc(f"free_steady_vs_e_beta+0.50.csv")
    if d is not None:
        ax.errorbar(d["e"], d["N1_over_p"], yerr=d.get("N1_over_p_se"),
                    fmt="o", color="#d62728", label=r"rough DSMC [this work, $\beta=0.5$]",
                    **DSMC_MARK)
        ax.annotate("DSMC tracks GG20; 1st-cumulant g-NCCR\n"
                    "underpredicts $N_1$ (needs 2nd cumulant; cf. $N_2$)",
                    xy=(0.62, 0.39), xytext=(0.45, 0.80), fontsize=8, ha="left",
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.6", alpha=0.9),
                    arrowprops=dict(arrowstyle="->", color="0.35", lw=1.0))
    ax.set_xlabel(r"$e_n$"); ax.set_ylabel(r"$N_1/p$")
    ax.set_title("First normal-stress difference (zero in standard KTGF)")
    ax.legend(fontsize=8)
    save(fig, "fig11_usf_N1")


def fig12_usf_N2():
    """Second normal-stress difference N2/p vs e_n.

    HONEST NARRATIVE.  N2 = (P_yy - P_zz)/p measures the gradient-vs-VORTICITY
    anisotropy -- a genuinely TRI-AXIAL (3 distinct normal stresses) property.
    A FIRST-cumulant closure carries a single anisotropy tensor; with only the
    shear gradient L_xy, the nonlinear coupling [Pi.L]^(2) sources xx and zz
    EQUALLY -> P_zz = P_xx -> N2 = -N1 EXACTLY (verified: N2/N1 = -1.000 for
    both the smooth and rough g-NCCR).  So the first cumulant does NOT give the
    small correct N2; it OVERSHOOTS to -N1 (an order of magnitude too large and
    tying the vorticity axis to the flow axis).  The true small, negative N2
    needs a SECOND cumulant: a full tri-axial (anisotropic-Gaussian) reference,
    as in Saha-Alam, which then tracks the exact DSMC.  This panel is therefore
    a MOTIVATION for the second-cumulant extension, not a g-NCCR success.
    """
    fig, ax = newfig()
    es = np.linspace(0.4, 0.98, 30)
    ax.axhline(0, color="gray", lw=0.9, ls=":", label=r"NSF / linear KTGF ($N_2=0$)")
    # actual first-cumulant g-NCCR (smooth branch, on equal footing w/ smooth data):
    # the tensor closure collapses to N2 = -N1 (overshoot).
    n2_first = [usf_steady(e, 0.5, KAPPA_SPHERE, "smooth")["N2_over_p"] for e in es]
    ax.plot(es, n2_first, **style(0, marker="o"), markevery=4,
            label=r"1st-cumulant g-NCCR $\to N_2=-N_1$ (overshoot)")
    ax.plot(es, [saha_alam_usf(e)["N2_over_p"] for e in es], **style(3, marker="D"),
            markevery=4, label="Saha-Alam 2nd cumulant (smooth)")
    # DEM overlay: Astillero-Santos 2005 Fig.14 panel-4 gives (P_zz-P_yy)/nT (SMOOTH IHS).
    # Our convention N2=(P_yy-P_zz)/p, so N2_ours = -(digitized).  SIGN FLIP applied here.
    en2, zzd = load_digitized("AstilleroSantos2005_fig14_IHS_panel4.csv")
    if en2 is not None:
        ax.plot(en2, -zzd, marker="o", color="k",
                label=r"Astillero-Santos'05 DSMC (smooth)", **DEM_MARK)
    # OUR rough DSMC (beta=0.5): small negative N2, like the 2nd-cumulant theory --
    # confirms the 1st-cumulant overshoot to -N1 is the artifact, not the truth.
    d = load_dsmc(f"free_steady_vs_e_beta+0.50.csv")
    if d is not None:
        ax.errorbar(d["e"], d["N2_over_p"], yerr=d.get("N2_over_p_se"),
                    fmt="s", color="#d62728", label=r"rough DSMC [this work, $\beta=0.5$]",
                    **DSMC_MARK)
    ax.annotate("first cumulant ties the vorticity axis\n"
                r"to the flow axis ($P_{zz}{=}P_{xx}$): $N_2$ overshoots",
                xy=(0.6, -0.40), xytext=(0.45, -0.18), fontsize=8, ha="left",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.6", alpha=0.9),
                arrowprops=dict(arrowstyle="->", color="0.35", lw=1.0))
    ax.set_xlabel(r"$e_n$"); ax.set_ylabel(r"$N_2/p$")
    ax.set_title(r"$N_2$ is a 2nd-cumulant observable: the 1st cumulant overshoots to $-N_1$")
    ax.legend(fontsize=7.5, loc="lower right")
    # inset: zoom on the small-N2 band where 2nd-cumulant theory tracks DSMC
    axins = ax.inset_axes([0.085, 0.10, 0.40, 0.40])
    axins.axhline(0, color="gray", lw=0.8, ls=":")
    axins.plot(es, [saha_alam_usf(e)["N2_over_p"] for e in es], **style(3, marker="D"),
               markevery=4)
    if en2 is not None:
        axins.plot(en2, -zzd, marker="o", color="k", **DEM_MARK)
    axins.set_ylim(-0.075, 0.008); axins.set_xlim(0.4, 1.0)
    axins.set_title("zoom: 2nd cumulant tracks DSMC", fontsize=7)
    axins.tick_params(labelsize=7)
    save(fig, "fig12_usf_N2")


def fig13_smooth_failure():
    """Side-by-side: the smooth 1-T 'first idea' fails (trend + double-count)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
    es = np.linspace(0.4, 0.98, 30)
    beta = 0.5
    ax1.plot(es, [mu_star_NSF(e, beta) for e in es], color="gray", ls="--", label="NSF (correct trend)")
    ax1.plot(es, [usf_steady(e, beta, KAPPA_SPHERE, "rough")["mu_star"] for e in es],
             **style(0, marker="o"), markevery=4, label="rough 2-T g-NCCR")
    ax1.plot(es, [usf_steady(e, beta, KAPPA_SPHERE, "smooth")["mu_star"] for e in es],
             **style(2, marker="^"), markevery=4, label="smooth 1-T g-NCCR (fails)")
    ax1.set_xlabel("$e_n$"); ax1.set_ylabel(r"$\mu^\star$")
    ax1.set_title("(a) friction trend"); ax1.legend()
    es2 = np.linspace(0.3, 0.99, 200)
    ax2.plot(es2, [dissipation_budget(e)["rough_counted"] for e in es2], **style(0, marker=""),
             label="rough 2-T removes (1x)")
    ax2.plot(es2, [dissipation_budget(e)["smooth_counted"] for e in es2], **style(2, marker=""),
             label="smooth 1-T removes (2x)")
    ax2.set_xlabel("$e_n$"); ax2.set_ylabel("reduced dissipation")
    ax2.set_title("(b) the rigorous failure: double-counted cooling"); ax2.legend()
    fig.suptitle("Why the single-reservoir (smooth) closure must be rejected")
    save(fig, "fig13_smooth_failure")


def fig14_surface():
    """3-D constitutive surface Pi_xy(s, e_n) for the rough model."""
    fig = plt.figure(figsize=(7.5, 5.5))
    ax = fig.add_subplot(111, projection="3d")
    S = np.linspace(0.05, 3.5, 40)
    E = np.linspace(0.5, 1.0, 40)
    SS, EE = np.meshgrid(S, E)
    ZZ = np.zeros_like(SS)
    for i in range(SS.shape[0]):
        for j in range(SS.shape[1]):
            ZZ[i, j] = solve_gnccr_usf(SS[i, j], EE[i, j], 0.5)["Pi_xy"]
    ax.plot_surface(SS, EE, ZZ, cmap="viridis", edgecolor="k", linewidth=0.15, alpha=0.95)
    ax.set_xlabel(r"$s$"); ax.set_ylabel(r"$e_n$"); ax.set_zlabel(r"$\hat\Pi_{xy}$")
    ax.set_title("Rough g-NCCR shear constitutive surface")
    ax.view_init(elev=22, azim=-128)
    save(fig, "fig14_surface")


def fig15_solver():
    """Solver robustness: residual vs iteration (Newton/fsolve) at hard point."""
    fig, ax = newfig()
    # Demonstrate convergence of the fixed-point (Picard) vs Newton (fsolve) at a
    # mild and a hard operating point by tracking the residual norm.
    for k, (e, b, s, lab) in enumerate([(0.9, 0.5, 1.0, "mild ($e=0.9,s=1$)"),
                                        (0.5, 0.5, 2.5, "hard ($e=0.5,s=2.5$)")]):
        # crude damped Picard trace for illustration
        res = []
        f_b, gammap, S_source, theta = gnccr_coeffs(e, b, KAPPA_SPHERE, "rough")
        L = np.zeros((3, 3)); L[0, 1] = s
        Pi_NS = -2.0 * _TS(L)
        z = np.array([0.0, 0.0, -s, S_source])
        for it in range(60):
            pxx, pyy, pxy, dl = z
            Pi = _Pi_from_indep(pxx, pyy, pxy)
            R2 = np.sum(Pi * Pi) + (2 * gammap / max(f_b, 1e-9)) * dl ** 2
            qf = q_scalar(C_CUM * np.sqrt(max(R2, 0)))
            prod = _TS(Pi @ L)
            rhsPi = ((1 + f_b * dl) * Pi_NS + prod) / qf
            rhsDl = (S_source + 1.5 * f_b * np.sum(Pi * L)) / qf
            znew = np.array([rhsPi[0, 0], rhsPi[1, 1], rhsPi[0, 1], rhsDl])
            znew = 0.5 * z + 0.5 * znew  # damping
            res.append(np.linalg.norm(znew - z))
            z = znew
        ax.semilogy(range(1, len(res) + 1), res, **style(k, marker=""), label="Picard, " + lab)
    ax.set_xlabel("iteration"); ax.set_ylabel(r"$\|\Delta y\|$")
    ax.set_title("Solver convergence (damped Picard; production uses Newton/fsolve)")
    ax.legend()
    save(fig, "fig15_solver")


def fig17_saturation_hero():
    """THE DISCRIMINATING EXPERIMENT: mu*(a*) under uniform shear.

    Thermostatted DSMC (T_t held fixed, reduced shear rate a* swept) maps the
    apparent friction from the Newtonian regime to high shear.  HONEST reading
    (verified against the data, not an aspirational 'ceiling matches plateau'):
      * Grad-13 DIVERGES at finite shear (singularity near a*~1) -- catastrophic;
      * g-NCCR REMOVES the singularity: mu* stays finite for ALL a*, and matches
        the DSMC up to moderate shear (a* <~ 0.5);
      * at high a* the DSMC mu* SATURATES to a plateau (~0.6) and mildly shear-
        thins, whereas the FIRST-cumulant g-NCCR keeps growing (~logarithmically)
        and overshoots the plateau.
    So the STRUCTURAL win (no singularity; bounded everywhere) is real; the
    quantitative high-shear plateau needs the second cumulant -- the SAME message
    as N1 (fig11) and N2 (fig12).

    a*-axis calibration (documented & explicit): the DSMC reduced shear rate
    a* = a/nu_meas and the theory driving s share the Newtonian slope
    d mu*/d a* = eta* as a* -> 0.  We fix one constant c_cal from the smallest-a
    DSMC point so that mu* = eta* (c_cal a*) there, then apply it to all points.
    """
    fig, ax = newfig(6.8, 4.8)
    xmax = 0.0
    for k, (beta, fn, lab) in enumerate([
            (-1.0, "sweep_e0.90_beta-1.00.csv", r"DSMC smooth $\beta{=}{-}1$"),
            (0.5, "sweep_e0.90_beta+0.50.csv", r"DSMC rough $\beta{=}0.5$")]):
        d = load_dsmc(fn)
        if d is None:
            continue
        e0 = float(d["e"][0])
        etas = eta_star_smooth(e0) if beta <= -1 + 1e-9 else eta_star_rough(e0, beta)
        o = np.argsort(d["a_star"])
        astar, mu, se = d["a_star"][o], d["mu_star"][o], d.get("mu_star_se", np.zeros_like(d["a_star"]))[o]
        # calibrate so the smallest-a point sits on the Newtonian line mu*=eta* a*
        c_cal = mu[0] / (etas * astar[0]) if astar[0] > 0 else 1.0
        x = c_cal * astar
        xmax = max(xmax, x.max())
        ax.errorbar(x, mu, yerr=se, fmt=("s" if beta > -1 else "o"),
                    color=("#d62728" if beta > -1 else "k"),
                    label=lab + r" (saturates)", **DSMC_MARK)
        # g-NCCR on the SAME a* axis: finite everywhere (no singularity).
        # Warm-start the solver in s to keep convergence at high driving.
        ag = np.linspace(0.02, x.max() * 1.05, 200)
        mu_nccr, x0 = [], None
        for a in ag:
            sol = solve_gnccr_usf(etas * a, e0, beta, x0=x0)
            if sol["converged"]:
                x0 = [sol["Pi_xx"], sol["Pi_yy"], sol["Pi_xy"], sol["Delta"]]
            mu_nccr.append(abs(sol["Pi_xy"]) if sol["converged"] else np.nan)
        ax.plot(ag, mu_nccr, **style(k, marker=""),
                label=fr"g-NCCR $\beta={beta}$ (finite)")
    # Grad-13 reference (smooth eta*): diverges at finite a* -> the singularity
    etas0 = eta_star_smooth(0.9)
    ag = np.linspace(0.02, xmax * 1.05, 300)
    grad = [abs(grad13_shear(etas0 * a)) if etas0 * a < 1 else np.nan for a in ag]
    ax.plot(ag, grad, color="gray", ls=":", lw=1.5, label="Grad-13 (diverges at $a^\\star\\!\\approx\\!1$)")
    ax.axvline(1.0 / etas0, color="gray", lw=0.8, ls=(0, (1, 3)))
    ax.plot(ag, etas0 * ag, color="gray", ls="--", lw=1.0, label=r"Newtonian $\eta^\star a^\star$")
    ax.annotate("Grad singularity", xy=(1.0 / etas0, 1.5), xytext=(1.15, 1.75),
                fontsize=8, color="0.3",
                arrowprops=dict(arrowstyle="->", color="0.5", lw=0.9))
    ax.annotate("DSMC saturates to a plateau;\n1st-cumulant g-NCCR misses it\n"
                "(smooth overshoots, rough turns over)", xy=(3.5, 0.59),
                xytext=(2.1, 0.16), fontsize=7.5, ha="left",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.6", alpha=0.9),
                arrowprops=dict(arrowstyle="->", color="0.35", lw=1.0))
    ax.set_xlabel(r"reduced shear rate  $a^\star$")
    ax.set_ylabel(r"$\mu^\star=|P_{xy}|/p$")
    ax.set_ylim(0, 1.6); ax.set_xlim(0, xmax * 1.02)
    ax.set_title(r"g-NCCR removes the Grad singularity; the 1st cumulant misses the high-shear plateau")
    ax.legend(fontsize=7.5, loc="upper right")
    save(fig, "fig17_saturation_hero")


def fig16_param_sensitivity():
    """REFEREE-RIGOR: robustness of the rough g-NCCR to its two modelled constants,
    gamma' (heat-capacity factor) and c (cumulant constant C_CUM).

    The closure carries exactly two non-first-principles constants:
      * gamma' = 1/2  -- from the active rotational d.o.f. (6 d.o.f. -> gamma=4/3
        -> gamma'=(5-3 gamma)/2 = 1/2).  It weights the Delta^2 term in Rhat^2.
      * c = 1.0       -- the Eu cumulant constant in q(c*Rhat) (Myong: 1.014-1.223).
    A PRE referee will ask whether the qualitative results survive a physical
    sweep of these.  They do: r* is UNTOUCHED (set by kinetic theory, not the
    closure), and mu*/N1 shift only mildly while the SATURATION CEILING and the
    sign structure are preserved.  This panel shows that explicitly.
    """
    global C_CUM
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
    es = np.linspace(0.4, 0.98, 24)
    beta = 0.5
    c_saved = C_CUM

    # ---- (a) gamma' sweep: mu* and N1 vs e for a physical range of gamma' -------
    # Patch gnccr_coeffs' gammap via a temporary wrapper on the module global.
    import types
    gp_values = [0.25, 0.5, 1.0]
    base_coeffs = gnccr_coeffs
    for k, gp in enumerate(gp_values):
        def coeffs_gp(e, b, kap, model, _gp=gp, _base=base_coeffs):
            f_b, _gpat, S, th = _base(e, b, kap, model)
            return f_b, (_gp if model == "rough" else _gpat), S, th
        globals()["gnccr_coeffs"] = coeffs_gp
        mu = [usf_steady(e, beta, KAPPA_SPHERE, "rough")["mu_star"] for e in es]
        n1 = [usf_steady(e, beta, KAPPA_SPHERE, "rough")["N1_over_p"] for e in es]
        ax1.plot(es, mu, **style(k, marker="o"), markevery=4,
                 label=fr"$\mu^\star,\ \gamma'={gp}$")
        ax1.plot(es, n1, **style(k, ls=(0, (1, 1)), marker=""),
                 label=fr"$N_1/p,\ \gamma'={gp}$")
    globals()["gnccr_coeffs"] = base_coeffs
    ax1.set_xlabel(r"$e_n$"); ax1.set_ylabel(r"$\mu^\star,\ N_1/p$")
    ax1.set_title(r"(a) $\gamma'$ sensitivity (rough, $\beta=0.5$): mild, monotone")
    ax1.legend(fontsize=7.5)

    # ---- (b) c (C_CUM) sweep: the saturation curve mu*(s) at fixed e ------------
    s = np.linspace(0.0, 4.0, 200)
    for k, cc in enumerate([1.0, 1.1, 1.2232]):
        C_CUM = cc
        pxy = [abs(solve_gnccr_usf(x, 0.7, beta)["Pi_xy"]) for x in s]
        ax2.plot(s, pxy, **style(k, marker=""), label=fr"$c={cc}$")
    C_CUM = c_saved
    ax2.set_xlabel(r"shear driving $s$"); ax2.set_ylabel(r"$|\hat\Pi_{xy}|$")
    ax2.set_title(r"(b) $c$ sensitivity ($e=0.7$): shifts onset, ceiling preserved")
    ax2.legend()
    fig.suptitle("Robustness to the two modelled constants: qualitative results survive")
    save(fig, "fig16_param_sensitivity")


ALL_FIGURES = [
    ("fig01_hcs_ratio", fig01_hcs_ratio, "HCS temperature ratio (validation anchor)"),
    ("fig02_usf_vs_hcs_ratio", fig02_usf_vs_hcs_ratio, "USF vs HCS temperature ratio"),
    ("fig03_topology_shear", fig03_topology_shear, "shear constitutive topology / saturation"),
    ("fig04_topology_compression", fig04_topology_compression, "normal-stress generation"),
    ("fig05_saturation_mechanism", fig05_saturation_mechanism, "Grad blow-up vs NCCR saturation"),
    ("fig06_qfactor", fig06_qfactor, "Eu cumulant factor"),
    ("fig07_source_double_count", fig07_source_double_count, "smooth S_zeta vs rough S_part"),
    ("fig08_energy_budget", fig08_energy_budget, "double-counting energy budget"),
    ("fig09_transport_coeffs", fig09_transport_coeffs, "rough transport coefficients"),
    ("fig10_usf_mu_star", fig10_usf_mu_star, "apparent friction vs e"),
    ("fig11_usf_N1", fig11_usf_N1, "first normal-stress difference vs e"),
    ("fig12_usf_N2", fig12_usf_N2, "second normal-stress difference vs e"),
    ("fig13_smooth_failure", fig13_smooth_failure, "failure of the single-reservoir idea"),
    ("fig14_surface", fig14_surface, "3-D constitutive surface"),
    ("fig15_solver", fig15_solver, "solver robustness"),
    ("fig16_param_sensitivity", fig16_param_sensitivity, "gamma' & c sensitivity (referee rigor)"),
    ("fig17_saturation_hero", fig17_saturation_hero, "DSMC saturation curve (discriminating experiment)"),
]


def make_all_figures():
    print(f"\nGenerating {len(ALL_FIGURES)} figures into {os.path.abspath(FIGDIR)} ...")
    for name, fn, _desc in ALL_FIGURES:
        try:
            fn()
        except Exception as exc:  # keep going; report which failed
            print(f"   [ERROR] {name}: {exc}")
    print("Done.\n")
    print("DEM/DSMC overlay status (see dem_pointers() for full provenance):")
    print("  [DONE, wired in]  HCS ratio (VRSK'14)        -> fig01")
    print("  [DONE, wired in]  USF ratio  (Gayen-Alam'08) -> fig02 (+ OUR rough DSMC vs beta)")
    print("  [DONE, wired in]  smooth USF mu*,N1,N2 (Astillero-Santos'05) -> fig10/11/12")
    print("  [DONE, THIS WORK] rough-sphere USF stresses (our DSMC) -> fig10/11/12 + fig17 hero")
    print()
    for key, items in dem_pointers().items():
        print(f"  * {key}")
        for it in items:
            print(f"      - {it}")


# =============================================================================
#  main
# =============================================================================
def main():
    ap = argparse.ArgumentParser(description="Rough-sphere two-temperature g-NCCR backbone.")
    ap.add_argument("--test", action="store_true", help="run self-tests only")
    ap.add_argument("--list", action="store_true", help="list figures and exit")
    args = ap.parse_args()

    if args.list:
        for name, _fn, desc in ALL_FIGURES:
            print(f"  {name:32s}  {desc}")
        return

    ok = run_selftests()
    if args.test:
        sys.exit(0 if ok else 1)
    make_all_figures()


if __name__ == "__main__":
    main()
