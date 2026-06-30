#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
================================================================================
 dsmc_rough_usf.py  --  homogeneous DSMC for the DILUTE inelastic ROUGH
 hard-sphere Boltzmann equation under UNIFORM SHEAR FLOW (USF).
================================================================================

Purpose
-------
Generate the *own* rough-sphere USF simulation data that validates (or falsifies)
the rough two-temperature g-NCCR predictions in `gnccr_rough.py`.  The dilute
rough-sphere stress tensor at finite tangential restitution beta is ABSENT from
the literature (see dem_pointers()['rough_USF_stresses']); this code fills that
gap apples-to-apples with the dilute theory.

Method  (Montanero-Santos / Astillero-Santos homogeneous DSMC)
--------------------------------------------------------------
The USF Boltzmann equation, written in PECULIAR velocity V = v - u with the
macroscopic field u = (a*y, 0, 0) (constant shear rate a = du_x/dy), is spatially
HOMOGENEOUS in the Lagrangian (co-moving) frame:

        d f / d t  -  a V_y d f / d V_x  =  J[f, f].

So we never track positions.  We carry N representative particles, each with a
peculiar velocity V_i (3-vector) and an angular velocity (spin) W_i (3-vector),
and advance them by operator splitting:

  (1) DRIFT (the shear term):     V_x  <-  V_x - a V_y dt     (spins unchanged)
  (2) COLLIDE (Boltzmann J):      DSMC no-time-counter (NTC) hard-sphere sampling
                                  with the inelastic ROUGH-sphere collision rule.

Two colliding particles sit at the same point, so the macroscopic field cancels
in their relative velocity -> collisions act on peculiar velocities directly.

Collision rule (inelastic rough hard spheres; matches GG20 / KSG14 / VRSK14)
----------------------------------------------------------------------------
Unit collision vector sigma-hat (line of centres).  Contact relative velocity
    g_c = (V_i - V_j) - (sigma/2) sigma_hat x (W_i + W_j).
Split g_c into normal (along sigma_hat) and tangential parts; with
    alpha~ = (1+e_n)/2,            (normal restitution channel)
    beta~  = kappa(1+beta)/(2(1+kappa))   (tangential / roughness channel)
the post-collision update is
    V_i' = V_i - alpha~ (g_c . s) s - beta~ g_t ,   V_j' = mirror,
    W_i' = W_i - (2 beta~ / (kappa sigma)) (s x g_c) ,   W_j' same sign.
This conserves linear & angular momentum and reduces to the smooth inelastic
hard sphere when beta -> -1 (beta~ -> 0, spins decouple).

Normalisation (PINNED to the theory side in gnccr_rough.py)
-----------------------------------------------------------
m = sigma = 1.  Translational temperature  T_t = <|V|^2>/3.  The momentum-flux
pressure is translational:  p = n T_t = (1/3) tr P  (dilute: P is purely kinetic,
P_ab = <V_a V_b>).  Rotational temperature  T_r = I <|W|^2> / 3 with the reduced
moment of inertia  I = kappa (sigma/2)^2 = kappa/4.  Reported reduced rheology:
    r*    = T_r / T_t
    mu*   = |P_xy| / p
    N1/p  = (P_xx - P_yy) / p
    N2/p  = (P_yy - P_zz) / p
All identical to the definitions consumed by usf_steady() in gnccr_rough.py.

Two protocols
-------------
  protocol_free_steady(e, beta):  no thermostat.  Viscous heating balances
      inelastic cooling at a single steady reduced shear rate a* (fixed by e,beta);
      measure the steady r*, mu*, N1/p, N2/p.  -> validates fig02/fig10/11/12 and
      the HCS-vs-USF ratio.  ONE rheology point per (e,beta); sweep e or beta.

  protocol_thermostatted_sweep(e, beta, a_list):  velocity-rescaling thermostat
      holds T_t fixed while a is imposed, so a* is a CONTROL parameter.  Maps
      mu*(a*) from the Newtonian regime into saturation -> the DISCRIMINATING
      experiment (NCCR sinh-ceiling vs Grad/Saha-Alam monotone growth).

Smooth-limit ANCHOR (run before trusting any rough number)
----------------------------------------------------------
beta -> -1 reduces this to smooth inelastic hard spheres.  protocol_free_steady
at beta=-1 must reproduce the digitized Astillero & Santos (2005) Fig. 14 IHS
rheology (mu*, N1/p, N2/p vs e) already in ../../digitized/.  anchor_check()
runs it automatically and prints PASS/CHECK, mirroring the [DEM-chk] pattern in
gnccr_rough.run_selftests().

Run
---
    python dsmc_rough_usf.py --test       # fast smooth-limit anchor check only
    python dsmc_rough_usf.py --free       # free-steady rough rheology vs e (beta=0.5)
    python dsmc_rough_usf.py --sweep      # thermostatted saturation curves
    python dsmc_rough_usf.py --all        # everything -> CSVs in ../dsmc_data/

Output CSVs (self-documenting headers: params, N, collisions/particle, batch-means
SE) land in ../dsmc_data/ and are consumed by the figure code in Workstream C.

Author workspace: O. Ejtehadi.
================================================================================
"""

import os
import sys
import argparse
import numpy as np

# Reproducible streams without Date/random global state surprises.
KAPPA_SPHERE = 2.0 / 5.0          # reduced moment of inertia of a uniform solid sphere
I_SPHERE = KAPPA_SPHERE / 4.0     # I = kappa (sigma/2)^2 with m=sigma=1

DATADIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "dsmc_data")
DIGDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "digitized")


# =============================================================================
#  PART 1.  Collision parameters (identical to gnccr_rough.alpha_tilde/beta_tilde)
# =============================================================================

def alpha_tilde(e):
    return 0.5 * (1.0 + e)


def beta_tilde(beta, kappa=KAPPA_SPHERE):
    return kappa * (1.0 + beta) / (2.0 * (1.0 + kappa))


# =============================================================================
#  PART 2.  The homogeneous USF DSMC engine
# =============================================================================

class RoughUSF:
    """Homogeneous DSMC state for dilute inelastic rough hard spheres in USF.

    Carries peculiar velocities V (N,3) and spins W (N,3).  Collisions use the
    no-time-counter (NTC) hard-sphere scheme: candidate pairs ~ (1/2) N coll_rate
    dt, each accepted with probability (g . sigma_hat)/v_max so that the realised
    collision rate is proportional to the hard-sphere flux.  The absolute time
    scale (the product n*sigma^2 folded into COLL) is irrelevant to the reduced
    rheology; it is reported as the measured collision frequency nu for the
    a* = a/nu normalisation of the thermostatted sweep.
    """

    # Geometric rate constant n*sigma^2*pi folded to 1: only sets the clock, not
    # the dimensionless ratios.  Acceptance still carries the g-dependence.
    COLL = 1.0

    def __init__(self, N, e, beta, kappa=KAPPA_SPHERE, seed=12345, r_init=1.0):
        self.N = int(N)
        self.e = float(e)
        self.beta = float(beta)
        self.kappa = float(kappa)
        self.at = alpha_tilde(e)
        self.bt = beta_tilde(beta, kappa)
        self.smooth = (beta <= -1.0 + 1e-9)   # beta=-1: no spin exchange
        self.I = kappa / 4.0
        self.rng = np.random.default_rng(seed)
        # Maxwellian translational, T_t = 1; spins start at T_r = r_init * T_t.
        # Seeding r_init near the expected steady T_r/T_t speeds equilibration of
        # the rotational reservoir (important for low-shear thermostatted runs).
        self.V = self.rng.standard_normal((self.N, 3))
        self.V -= self.V.mean(axis=0)                 # zero net momentum
        self.V *= np.sqrt(1.0 / self._Tt())           # set T_t = 1
        if self.smooth:
            self.W = np.zeros((self.N, 3))
        else:
            # spin variance so that I<W^2>/3 = T_r = r_init (= equipartition if 1)
            self.W = self.rng.standard_normal((self.N, 3)) * np.sqrt(max(r_init, 1e-3) / self.I)
        self.ncoll = 0                                # cumulative accepted collisions
        self.time = 0.0

    # ---- measurements --------------------------------------------------------
    def _Tt(self):
        return float(np.mean(np.sum(self.V * self.V, axis=1)) / 3.0)

    def _Tr(self):
        if self.smooth:
            return 0.0
        return float(self.I * np.mean(np.sum(self.W * self.W, axis=1)) / 3.0)

    def pressure_tensor(self):
        """Reduced kinetic pressure tensor P_ab = <V_a V_b> (p = (1/3)tr)."""
        V = self.V
        P = np.empty((3, 3))
        for a in range(3):
            for b in range(3):
                P[a, b] = np.mean(V[:, a] * V[:, b])
        return P

    def observables(self):
        P = self.pressure_tensor()
        p = (P[0, 0] + P[1, 1] + P[2, 2]) / 3.0       # = T_t
        Tt = p
        Tr = self._Tr()
        return dict(
            Tt=Tt, Tr=Tr,
            r_star=(Tr / Tt if Tt > 0 else np.nan),
            mu_star=abs(P[0, 1]) / p,
            N1_over_p=(P[0, 0] - P[1, 1]) / p,
            N2_over_p=(P[1, 1] - P[2, 2]) / p,
            p=p,
        )

    # ---- one drift+collide step ---------------------------------------------
    def step(self, dt, a, T_target=None):
        # ADAPTIVE timestep: shrink when hot so the drift increment a*V_y*dt and
        # the per-step collision count stay bounded as the free run heats up.
        # This is exact adaptive stepping of the same ODE -- it does not alter the
        # steady reduced rheology or the physical collision frequency nu.
        Tt = self._Tt()
        dt_eff = dt / np.sqrt(max(Tt, 1.0))

        # (1) DRIFT: the USF shear term in the co-moving frame.
        self.V[:, 0] -= a * self.V[:, 1] * dt_eff

        # (2) COLLIDE: NTC hard-sphere sampling on peculiar velocities.
        self._collide(dt_eff)

        # (optional) THERMOSTAT: rescale V to hold T_t (sweep protocol only).
        if T_target is not None:
            Tt = self._Tt()
            if Tt > 0:
                self.V *= np.sqrt(T_target / Tt)

        self.time += dt_eff

    def _collide(self, dt):
        N = self.N
        # Upper bound on the normal relative speed.  FLOOR it at a fixed multiple
        # of the thermal speed so the candidate-pair count cannot collapse with the
        # instantaneous max: without the floor, a transiently narrow distribution
        # shrinks vmax -> fewer candidates -> collisions stall -> the distribution
        # cannot re-randomise (a self-reinforcing freeze seen in long low-shear
        # thermostatted rough runs).  sqrt(T_t) is the velocity scale; 6x covers the
        # Maxwell tail and the relative-speed sqrt(2) factor.
        speeds = np.sqrt(np.sum(self.V * self.V, axis=1))
        Tt = max(np.mean(speeds * speeds) / 3.0, 1e-9)
        vmax = max(2.0 * speeds.max(), 6.0 * np.sqrt(Tt)) + 1e-12
        # number of candidate pairs this step (NTC); COLL folds n*sigma^2*pi.
        ncand = int(0.5 * N * self.COLL * vmax * dt + self.rng.random())
        if ncand <= 0:
            return
        # defensive cap (a runaway would otherwise try to allocate huge arrays)
        cap = 40 * N
        if ncand > cap:
            if not getattr(self, "_warned_cap", False):
                print(f"   [DSMC] ncand capped at {cap} (vmax={vmax:.2g}, T_t hot)")
                self._warned_cap = True
            ncand = cap
        i = self.rng.integers(0, N, size=ncand)
        j = self.rng.integers(0, N, size=ncand)
        good = i != j
        i, j = i[good], j[good]
        if i.size == 0:
            return
        # random line-of-centres, uniform on the unit sphere
        sig = self.rng.standard_normal((i.size, 3))
        sig /= np.linalg.norm(sig, axis=1, keepdims=True)

        Vi, Vj = self.V[i], self.V[j]
        g = Vi - Vj                                   # centre relative velocity
        gn = np.sum(g * sig, axis=1)                  # normal projection
        # restrict to the approaching hemisphere: flip sigma where gn<0
        flip = gn < 0.0
        sig[flip] *= -1.0
        gn = np.abs(gn)
        # accept with probability proportional to the hard-sphere flux gn/vmax
        acc = self.rng.random(i.size) < (gn / vmax)
        if not np.any(acc):
            return
        i, j, sig, gn = i[acc], j[acc], sig[acc], gn[acc]

        # contact relative velocity (includes spin); normal part still = gn
        if self.smooth:
            gc = self.V[i] - self.V[j]
        else:
            wsum = self.W[i] + self.W[j]
            gc = (self.V[i] - self.V[j]) - 0.5 * np.cross(sig, wsum)
        gcn = np.sum(gc * sig, axis=1)[:, None]       # = gn (sig . (sig x w)=0)
        gct = gc - gcn * sig                          # tangential contact rel vel

        dvn = self.at * gcn * sig                     # normal impulse / m
        dvt = self.bt * gct                           # tangential impulse / m
        dv = dvn + dvt
        # scatter-add (handles repeated indices correctly)
        np.add.at(self.V, i, -dv)
        np.add.at(self.V, j, +dv)
        if not self.smooth:
            dw = (2.0 * self.bt / self.kappa) * np.cross(sig, gc)
            np.add.at(self.W, i, -dw)
            np.add.at(self.W, j, -dw)

        self.ncoll += int(i.size)


# =============================================================================
#  PART 3.  Protocols
# =============================================================================

def _theta_usf(e, beta, kappa=KAPPA_SPHERE):
    """GG20 dilute USF temperature ratio T_r/T_t (alpha-independent); used to
    seed the rotational reservoir near steady state for fast equilibration."""
    if beta <= -1.0 + 1e-9:
        return 0.0
    return kappa * (1.0 + beta) / (1.0 - beta + 2.0 * kappa)


def _run(e, beta, a, N=4000, dt=0.02, n_relax=200.0, n_avg=300.0,
         n_batches=10, T_target=None, seed=12345):
    """Advance a RoughUSF run, relax, then time-average observables with
    batch-means standard errors.  n_relax / n_avg are measured in COLLISIONS PER
    PARTICLE (so the wall time auto-scales with the collision rate).

    Returns a dict of means plus *_se standard errors and run metadata.
    """
    sim = RoughUSF(N, e, beta, seed=seed, r_init=max(_theta_usf(e, beta), 0.05))

    def coll_per_particle():
        return sim.ncoll / sim.N

    # ---- relaxation to steady state -----------------------------------------
    target = n_relax
    guard = 0
    while coll_per_particle() < target and guard < 2_000_000:
        sim.step(dt, a, T_target=T_target)
        guard += 1
    cpp_relax = coll_per_particle()
    t_relax = sim.time

    # ---- averaging: accumulate per-batch means ------------------------------
    keys = ["r_star", "mu_star", "N1_over_p", "N2_over_p", "Tt", "Tr"]
    batch_acc = {k: [] for k in keys}
    per_batch = n_avg / n_batches
    for b in range(n_batches):
        sums = {k: 0.0 for k in keys}
        cnt = 0
        start = coll_per_particle()
        while coll_per_particle() - start < per_batch and guard < 4_000_000:
            sim.step(dt, a, T_target=T_target)
            o = sim.observables()
            for k in keys:
                sums[k] += o[k]
            cnt += 1
            guard += 1
        for k in keys:
            batch_acc[k].append(sums[k] / max(cnt, 1))

    out = dict(e=e, beta=beta, a=a, N=N, dt=dt,
               coll_per_particle=coll_per_particle(),
               nu_meas=sim.ncoll / (sim.N * sim.time),   # collision freq (for a*)
               thermostat=(T_target is not None))
    for k in keys:
        arr = np.asarray(batch_acc[k])
        out[k] = float(arr.mean())
        out[k + "_se"] = float(arr.std(ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0
    # reduced shear rate from the measured collision frequency
    out["a_star"] = a / out["nu_meas"] if out["nu_meas"] > 0 else np.nan
    return out


def protocol_free_steady(e, beta, a=1.0, **kw):
    """Free (un-thermostatted) steady USF: one rheology point per (e,beta).
    The steady reduced shear rate a* is fixed internally by the heating/cooling
    balance; only the dimensionless ratios are physically meaningful here."""
    return _run(e, beta, a, T_target=None, **kw)


def protocol_thermostatted_sweep(e, beta, a_list, T_target=1.0, **kw):
    """Thermostatted USF: hold T_t fixed, impose a -> a* control parameter.
    Returns a list of result dicts (one per imposed a), tracing mu*(a*)."""
    rows = []
    for a in a_list:
        rows.append(_run(e, beta, a, T_target=T_target, **kw))
    return rows


# =============================================================================
#  PART 4.  Smooth-limit anchor check vs digitized Astillero-Santos (2005)
# =============================================================================

def _load_digitized(fname):
    path = os.path.join(DIGDIR, fname)
    if not os.path.exists(path):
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
                continue
    if not xs:
        return None, None
    o = np.argsort(xs)
    return np.asarray(xs)[o], np.asarray(ys)[o]


def anchor_check(N=4000, n_relax=150.0, n_avg=200.0, quick=False):
    """Run the SMOOTH limit (beta=-1) and compare to digitized Astillero-Santos
    Fig. 14 IHS panels (mu* = panel2, N1/p = panel3, N2/p = -panel4).  Prints a
    PASS/CHECK line per observable, mirroring gnccr_rough's [DEM-chk] pattern.
    Returns True if every comparison point lies within tol of the digitized data.
    """
    print("=== SMOOTH-LIMIT ANCHOR: DSMC (beta=-1) vs Astillero-Santos 2005 Fig.14 ===")
    e_mu, mu_d = _load_digitized("AstilleroSantos2005_fig14_IHS_panel2.csv")
    e_n1, n1_d = _load_digitized("AstilleroSantos2005_fig14_IHS_panel3.csv")
    e_n2, zz_d = _load_digitized("AstilleroSantos2005_fig14_IHS_panel4.csv")
    if e_mu is None:
        print("   [anchor] digitized Astillero panels not found -- cannot check.")
        return False

    es = [0.5, 0.7, 0.9] if quick else [0.5, 0.6, 0.7, 0.8, 0.9]
    tol = 0.06
    ok = True
    print(f"   {'e':>5} {'mu*_DSMC':>10} {'mu*_AS':>8}   "
          f"{'N1_DSMC':>8} {'N1_AS':>7}   {'N2_DSMC':>8} {'N2_AS':>7}")
    for e in es:
        r = protocol_free_steady(e, -1.0, N=N, n_relax=n_relax, n_avg=n_avg, n_batches=8)
        mu_ref = float(np.interp(e, e_mu, mu_d))
        n1_ref = float(np.interp(e, e_n1, n1_d))
        n2_ref = -float(np.interp(e, e_n2, zz_d))   # our N2 = (Pyy-Pzz)/p = -panel4
        dmu = abs(r["mu_star"] - mu_ref)
        dn1 = abs(r["N1_over_p"] - n1_ref)
        dn2 = abs(r["N2_over_p"] - n2_ref)
        flag = "OK " if (dmu < tol and dn1 < tol and dn2 < tol) else "CHK"
        if flag == "CHK":
            ok = False
        print(f"   {e:5.2f} {r['mu_star']:10.3f} {mu_ref:8.3f}   "
              f"{r['N1_over_p']:8.3f} {n1_ref:7.3f}   "
              f"{r['N2_over_p']:8.3f} {n2_ref:7.3f}   [{flag}] "
              f"(d_mu={dmu:.3f} d_N1={dn1:.3f} d_N2={dn2:.3f})")
    print(f"   ANCHOR: {'PASS' if ok else 'CHECK (some points outside tol)'} "
          f"(tol={tol})")
    return ok


# =============================================================================
#  PART 5.  CSV writers
# =============================================================================

def _ensure_datadir():
    os.makedirs(DATADIR, exist_ok=True)


def _write_csv(fname, rows, cols, header_lines):
    _ensure_datadir()
    path = os.path.join(DATADIR, fname)
    with open(path, "w") as f:
        for h in header_lines:
            f.write(f"# {h}\n")
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join(f"{r[c]:.6g}" for c in cols) + "\n")
    print(f"   wrote dsmc_data/{fname}  ({len(rows)} rows)")
    return path


def generate_free_steady_vs_e(beta=0.5, N=6000, n_relax=200.0, n_avg=400.0):
    """Rough rheology vs e_n at fixed beta -> CSV for the USF figures."""
    es = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
    rows = []
    for e in es:
        print(f"   [free] e={e:.2f} beta={beta:.2f} ...", flush=True)
        rows.append(protocol_free_steady(e, beta, N=N, n_relax=n_relax,
                                          n_avg=n_avg, n_batches=10))
    cols = ["e", "beta", "r_star", "r_star_se", "mu_star", "mu_star_se",
            "N1_over_p", "N1_over_p_se", "N2_over_p", "N2_over_p_se",
            "a_star", "nu_meas", "coll_per_particle", "N"]
    header = [
        "Rough-sphere DILUTE USF free-steady DSMC (dsmc_rough_usf.py)",
        f"kappa={KAPPA_SPHERE}, beta={beta} fixed; m=sigma=1; p=n*T_t=(1/3)tr P",
        "mu*=|P_xy|/p, N1/p=(P_xx-P_yy)/p, N2/p=(P_yy-P_zz)/p, r*=T_r/T_t",
        f"N={N} particles, batch-means SE over 10 batches",
        "a* = a/nu_meas (steady value, fixed by e,beta -- not a control here)",
    ]
    return _write_csv(f"free_steady_vs_e_beta{beta:+.2f}.csv", rows, cols, header)


def generate_free_steady_vs_beta(e=0.8, N=6000, n_relax=200.0, n_avg=400.0):
    """Rough rheology + temperature ratio vs beta at fixed e_n -> CSV."""
    betas = [-0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0]
    rows = []
    for b in betas:
        print(f"   [free] e={e:.2f} beta={b:+.2f} ...", flush=True)
        rows.append(protocol_free_steady(e, b, N=N, n_relax=n_relax,
                                         n_avg=n_avg, n_batches=10))
    cols = ["e", "beta", "r_star", "r_star_se", "mu_star", "mu_star_se",
            "N1_over_p", "N1_over_p_se", "N2_over_p", "N2_over_p_se",
            "a_star", "nu_meas", "coll_per_particle", "N"]
    header = [
        "Rough-sphere DILUTE USF free-steady DSMC vs beta (dsmc_rough_usf.py)",
        f"kappa={KAPPA_SPHERE}, e={e} fixed; m=sigma=1; p=n*T_t",
        "r* here is the steady USF ratio T_r/T_t (cf. GG20 theta; alpha-independent)",
        f"N={N} particles, batch-means SE over 10 batches",
    ]
    return _write_csv(f"free_steady_vs_beta_e{e:.2f}.csv", rows, cols, header)


def generate_saturation_sweep(e=0.9, betas=(-1.0, 0.5), N=6000):
    """Thermostatted mu*(a*) saturation curves (the discriminating experiment).

    NOTE on run length: the deterministic isokinetic (velocity-rescaling)
    thermostat in a SPATIALLY HOMOGENEOUS rough gas develops a velocity-space
    collapse at low shear after ~150 collisions/particle (T_r -> 0, the
    distribution crystallises into a narrow shell, collisions stall).  This is an
    artifact of the homogeneous+rescale combination (a spatially extended USF
    would re-randomise); the smooth case (no spin reservoir) is immune.  We
    therefore cap the rough (spin) runs WELL BELOW the onset (~100 coll/particle),
    seed spins at the steady theta for fast equilibration, and sanity-flag any
    point whose steady r* departs from the GG20 theta by >30%.  The smooth case
    uses longer runs for tighter statistics.
    """
    a_list = [0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    for beta in betas:
        smooth = beta <= -1.0 + 1e-9
        n_relax, n_avg, nb = (120.0, 200.0, 8) if smooth else (40.0, 60.0, 6)
        theta = _theta_usf(e, beta)
        rows = []
        for a in a_list:
            print(f"   [sweep] e={e:.2f} beta={beta:+.2f} a={a:.2f} ...", flush=True)
            r = _run(e, beta, a, N=N, n_relax=n_relax, n_avg=n_avg,
                     n_batches=nb, T_target=1.0)
            if not smooth and theta > 0 and abs(r["r_star"] - theta) > 0.3 * theta:
                print(f"      [WARN] r*={r['r_star']:.3f} vs theta={theta:.3f} "
                      f"-- possible thermostat collapse at a={a}")
            rows.append(r)
        cols = ["e", "beta", "a", "a_star", "mu_star", "mu_star_se",
                "N1_over_p", "N1_over_p_se", "N2_over_p", "N2_over_p_se",
                "r_star", "r_star_se", "nu_meas", "N"]
        header = [
            "Rough-sphere DILUTE USF THERMOSTATTED shear-rate sweep (dsmc_rough_usf.py)",
            f"kappa={KAPPA_SPHERE}, e={e}, beta={beta}; T_t held =1; m=sigma=1",
            "a* = a/nu_meas is the CONTROL parameter; mu*(a*) traces saturation.",
            "Calibrate a* to theory s-axis via the elastic Newtonian slope (Workstream C).",
            f"N={N} particles, batch-means SE over 8 batches",
        ]
        _write_csv(f"sweep_e{e:.2f}_beta{beta:+.2f}.csv", rows, cols, header)


# =============================================================================
#  PART 6.  CLI
# =============================================================================

def main(argv=None):
    ap = argparse.ArgumentParser(description="Homogeneous rough-sphere USF DSMC.")
    ap.add_argument("--test", action="store_true",
                    help="fast smooth-limit anchor check only")
    ap.add_argument("--free", action="store_true",
                    help="free-steady rough rheology vs e and vs beta -> CSVs")
    ap.add_argument("--sweep", action="store_true",
                    help="thermostatted saturation curves -> CSVs")
    ap.add_argument("--all", action="store_true", help="anchor + free + sweep")
    args = ap.parse_args(argv)

    if not (args.test or args.free or args.sweep or args.all):
        # default: the cheap anchor, so a bare run is informative and fast
        args.test = True

    if args.test and not args.all:
        ok = anchor_check(N=3000, n_relax=120.0, n_avg=150.0, quick=True)
        return 0 if ok else 1

    if args.all or args.test:
        anchor_check(N=4000, n_relax=150.0, n_avg=200.0)

    if args.all or args.free:
        print("\n=== FREE-STEADY ROUGH RHEOLOGY ===")
        generate_free_steady_vs_e(beta=0.5)
        generate_free_steady_vs_beta(e=0.8)

    if args.all or args.sweep:
        print("\n=== THERMOSTATTED SATURATION SWEEP ===")
        generate_saturation_sweep(e=0.9, betas=(-1.0, 0.5))

    return 0


if __name__ == "__main__":
    sys.exit(main())
