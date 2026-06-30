# Two-temperature granular NCCR — rough-sphere USF model & DSMC benchmark

Reproduction code and data for the manuscript

> **Why a single-temperature granular NCCR must fail, and a two-reservoir cure:
> a structural theorem and rough-sphere DSMC benchmark**
> O. Ejtehadi (School of Mechanical and Aerospace Engineering, ACTRC & ReCAPT,
> Gyeongsang National University). Prepared for *Physical Review E*.

This repository contains everything needed to regenerate every figure, DSMC
dataset, and the compiled manuscript.

## What's here

```
gNCCR_v0/
  code/
    gnccr_rough.py        # constitutive backbone: two-temperature g-NCCR closure,
                          #   self-tests, and all publication figures
    dsmc_rough_usf.py     # homogeneous rough-sphere USF DSMC (the new benchmark)
  dsmc_data/              # DSMC output CSVs (self-documenting headers, batch-means SE)
  figures/               # generated figures (PDF + PNG); the paper includes 7 of these
  paper/
    pre_rough_gnccr.tex   # REVTeX 4-2 manuscript
    refs_rough_gnccr.bib  # bibliography
    pre_rough_gnccr.pdf   # compiled draft
digitized/               # literature DEM/DSMC data digitized for overlays
                         #   (Astillero–Santos 2005, Gayen–Alam 2008, Vega Reyes et al. 2014)
```

The two scripts resolve their inputs/outputs by **relative path**, so keep the
directory layout intact.

## Reproducing

Requires Python 3.9+ with NumPy, SciPy, Matplotlib (`pip install -r requirements.txt`).

```bash
cd gNCCR_v0/code

# 1. Model self-tests only (fast):
python gnccr_rough.py --test

# 2. Regenerate ALL figures into ../figures/ :
python gnccr_rough.py

# 3. Regenerate the DSMC benchmark datasets into ../dsmc_data/ :
python dsmc_rough_usf.py --test     # smooth-limit anchor check (Astillero–Santos)
python dsmc_rough_usf.py --all      # free-steady + thermostatted-sweep datasets
```

The DSMC is a spatially homogeneous Montanero–Santos / Astillero–Santos style
solver for the dilute inelastic **rough** hard-sphere Boltzmann equation under
uniform shear. It is validated in the smooth limit against Astillero–Santos
(2005) and at finite tangential restitution against the exact Gómez-González–
Garzó (2020) closure.

## Building the manuscript

```bash
cd gNCCR_v0/paper
pdflatex pre_rough_gnccr
bibtex   pre_rough_gnccr
pdflatex pre_rough_gnccr
pdflatex pre_rough_gnccr
```

The figures are included from `../figures/` (already present), so the manuscript
compiles without re-running the Python.

## Key results

- **Structural theorem** — a single-temperature granular NCCR cannot host a
  legitimate non-gradient (Haff-type) source; it double-counts the collisional
  cooling already removed by the energy balance.
- **Two-reservoir cure** — rough spheres supply the rotational reservoir; the
  excess normal stress measures the translational/rotational partition.
- **DSMC benchmark** — confirms the stationary temperature ratio r* = T_r/T_t and
  the removal of the Grad-13 singularity; honestly bounds the first-cumulant
  accuracy (it underpredicts N₁ and overshoots N₂ — both traceable to the second
  cumulant, scoped as the next step).

## License

Code and data: MIT (see `LICENSE`). Manuscript text and figures © the author.
