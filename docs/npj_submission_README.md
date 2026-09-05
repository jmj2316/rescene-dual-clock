# Rescene — npj submission package

**Target: npj Climate and Atmospheric Science.** Single paper (the earlier
cascade/emulator split was abandoned: the cascade measurement depends on the
emulator's step decomposition, so neither half stands alone).

## Contents
| file | what it is |
|---|---|
| `DRAFT.md` | manuscript — Abstract, Methods, Results, limitations |
| `FIGURE_CAPTIONS.md` | full caption for every figure, plus the provenance audit |
| `RELATED_WORK.md` | positioning against prior art; read before writing the Intro |
| `METHODS_DEVELOPMENT_LOG.md` | what failed and why (the informative negative results) |
| `figures/main/` | Fig 1–10, PNG at 600 dpi + vector PDF |
| `figures/supplementary/` | Fig S1–S8, same |

## Figure spec
All figures are drawn at **true final size**: 180 mm (double column) or 120 mm,
height under the 170 mm limit, type at 6–7 pt, rules ≥ 0.25 pt, panel labels as
**bold lower-case letters**, no figure-level titles (captions carry them), vector
PDF alongside every raster. Built via `scripts/npj_style.py`.

## Figure order and why — 5 main figures
Consolidated from an earlier 10-figure set, for the density FuXi used in this
journal. Nothing was discarded; the panels that came out of the main text are in
the supplement.

1. **architecture** — the system (a) and how the perturbation is band-limited (b).
   Only two panels: the slow-clock module internals and the training/rollout
   detail are implementation, and moved to Fig S1.
2. **why generative** — the deterministic wrapper is a damped field, not a forecast.
3. **the cascade, measured** — the headline. Panels a–b are the *indirect*
   observation (we force only k ≤ 20, yet the run carries realistic k ≥ 20 power);
   c–f are the *direct* budget measurement that explains it. That order is
   deliberate: reversing it states the answer before the question.
4. **climate realism** — variability, blocking, ten-year stability.
5. **forecast quality** — calibration, and why the S2S RMSE comparison misleads.

## Known gaps before submission
- Inference constants (AR ρ, k-cut, per-variable amplitudes) are tuned on the
  verification year; leave-one-year-out cross-validation is not done.
- One backbone. A same-family second checkpoint (Stormer epoch-049, ~15 lines to
  wire up) would answer "is this one model's quirk?" cheaply; a different-family
  one (ArchesWeather-M, Pangu-style Swin) needs a ~150-line adapter and a 24 h ↔
  6 h reconciliation.
- Fig S6 shows three β curves, not four — `gen_10y_relax09.npz` was never
  produced, but the caption discusses β = 0.9. Either run it or amend the caption.
- The 100-year, 8-member free run is still integrating; Fig 8 currently shows the
  10-year run.
