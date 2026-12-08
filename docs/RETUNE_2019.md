# Re-tuning the inference-time constants on the last training year (2019)

> **Round 1 below is superseded by Round 2 (end of this file).** Round 1 used the historical
> 4-donor-year nudge target and a full-field 45°N band-power criterion; both turned out to be
> poor choices (see Round 2). Round-1 numbers are kept because they were reported to the test year once.

The first calibration (v1.0.0: mid-band damping 0.55, T2m ×0.70, MSLP ×2.7) set the constants from
spread/skill measured on the 2022 test IC, i.e. on the verification data. This note redoes the tuning on
**2019, the last year of the training split**, and evaluates 2022 once per round.

## Protocol

- Data split: train 1979–2019, val 2020, test 2021–2022 (2021 is not used).
- Fixed, not tuned: spectral head `gen_spec_v2/best.pt`, slow clock `season_v2/best.pt`, k-cut 20,
  AR(1) ρ = 0.9, global `pert_scale` 1.0, 16 members, 360 steps (90 d), seed 0.
- Tuned (same three knobs as before, nothing added): `mid_damp`, `var_scale` for T2m and MSLP.
  Z500 has no amplitude knob.
- Tuning set: 2019, four ICs (file index 0, 360, 720, 1080 = 1 Jan, 1 Apr, 1 Jul, 1 Oct).
  The earlier single-IC protocol overfits one season (below). The ERA5 reference spectrum is the
  2019 annual mean at 45°N; a season-matched reference is reported as a diagnostic.
- Procedure (one calibration step + one verification, no further iteration):
  1. run the deployed constants (A) on the four ICs;
  2. T2m/MSLP spread is exactly proportional to its `var_scale` (measured: ×1.43 scale → ×1.43
     spread), so the scale that gives spread/skill = 1 is closed-form; `mid_damp` from the power law
     mid-band power ∝ damp^1.78 fitted on the 1-Jan pair (A vs no damping);
  3. candidate D = (mid 0.70, T2m 0.72, MSLP 2.9), run on the same four ICs;
  4. freeze rule fixed in advance: keep D if pooled spread/skill is within 0.9–1.1 and the mid-band
     ratio within 0.85–1.15, otherwise report it as is. **No further changes were made.**
- Test: frozen D and the deployed A run once on 2022-01-01 (`--split test`), identical seed and protocol.
- Caveat: 2019 was also the validation year used to pick `best.pt` of the slow clock and the
  generative head (training used 2000–2016); the generative `best.pt` is its epoch-0 checkpoint.
- The climatology nudge target (`_doy_clim_norm`) shuffles donor years with the global RNG; all
  runs here seed it (`scripts/tune2019_run.py`), so numbers differ slightly from the old
  `ensemble_gen_cal.npz`.

## Result on the tuning year (2019, 4 ICs pooled, mean over leads 7/14/30/60/90 d)

| constants | spread/skill Z500 | T2m | MSLP | mid band (annual ref) | mid band (season-matched ref) |
|---|---|---|---|---|---|
| A deployed (0.55 / 0.70 / 2.7) | 0.83 | 0.92 | 0.87 | 0.64 | 0.74 |
| **D frozen (0.70 / 0.72 / 2.9)** | **0.87** | **0.99** | **0.96** | **0.95** | **1.10** |

Freeze rule: T2m, MSLP and mid band are inside the bands. **Z500 = 0.87 is below 0.9**; it has no
amplitude knob and was left as is (the old 2022 numbers were 0.83–0.89 too).

Per IC (D, annual reference): mid band 1.30 (1 Jan), 0.95 (1 Apr), 0.67 (1 Jul), 0.89 (1 Oct).
Against the season-matched reference: 1.27, 0.82, 1.35, 0.96. The constants do not vary with the
season while the real eddy activity does, so the mid band is ~30 % too strong in winter/summer
and too weak in spring; a single-IC calibration (the old protocol) would have picked a very
different value depending on the month.

## Held-out test: 2022-01-01 IC, 16 members, one evaluation

| | spread/skill Z500 | T2m | MSLP | mid band (annual ref) | mid band (matched) |
|---|---|---|---|---|---|
| A deployed | 0.85 | 0.91 | 0.86 | 0.86 | 0.79 |
| **D frozen** | **0.88** | **0.97** | **0.95** | **1.29** | **1.19** |

The 2019-tuned constants transfer: spread/skill is better than the test-tuned deployed values
for all three fields. The mid band is above 1 on this January IC (also 1.30 on 1 Jan 2019, so it
is the season, not the year).

Ensemble-mean RMSE next to climatology RMSE (physical units, 2022-01-01 IC):

| lead (d) | Z500 RMSE D (dam) | Z500 clim | T2m RMSE D (K) | T2m clim | MSLP RMSE D (hPa) | MSLP clim |
|---|---|---|---|---|---|---|
| 7 | 9.24 | 8.12 | 3.49 | 2.80 | 7.71 | 6.79 |
| 14 | 9.12 | 8.87 | 3.16 | 2.70 | 8.99 | 8.47 |
| 30 | 9.45 | 7.94 | 3.06 | 2.38 | 7.11 | 6.49 |
| 60 | 8.99 | 8.37 | 2.96 | 2.48 | 7.46 | 7.11 |
| 90 | 8.95 | 8.60 | 2.97 | 2.57 | 8.18 | 7.49 |

The ensemble mean is **not better than climatology** at any lead (unchanged by the re-tune and
already stated in §3.4: the ensemble mean is a damped field, the members are weather).

## What the new constants change downstream

Everything generated with the old constants is stale: the ensemble behind Fig 3 (spectra,
`ensemble_gen_cal.npz`), the budget `spectral_flux.npz`, Fig 5 (calibration, CRPS, rank
histograms, `compare_generative_vs_s2s.py`), Fig 2 day-30 fields (`make_fig2_day30_fields.py`) and
the 10-year / 100-year climate runs behind Fig 4 (`generate_generative_climate_cache.py`).
The argparse defaults of those scripts still carry the old constants (README "Deployed inference
constants"); they are **not changed yet** and nothing has been regenerated except the budget below.

## Files

- `scripts/tune2019_run.py`, `scripts/tune2019_job.sh`, `scripts/tune2019_eval.py`
- `results/rescene_longterm/tune2019/` (npz per run, logs, `done.txt`, eval JSON)


---

# Round 2 — clean climatology and an anomaly-amplitude criterion (pre-registered)

*Written on 2026-10-03 before any Round-2 run.*

## Why Round 1 is not the final answer

1. **Nudge target noise.** `_doy_clim_norm` averages only 4 random donor years (3 at training), so the
   target carries ~1/4 of a weather anomaly as sampling noise. Same constants, same IC (2019-01-01),
   16 donors instead of 4: spread/skill 0.84/0.81/0.86 → 0.89/0.86/0.92 with unchanged spread, and the
   ensemble-mean RMSE excess over climatology falls by ~45 % (Z500), ~30 % (T2m), ~85 % (MSLP).
   Round-1 `var_scale` values therefore partly compensated mean error by inflating spread.
2. **Criterion.** Round 1 set `mid_damp` from the full-field 45°N power. Full-field band energies
   at k ≥ 20 are 87–100 % stationary field (decomposed from five anomaly scalings), so that
   criterion does not measure weather variability. Against anomaly amplitude (member − clim) / (ERA5 − clim)
   the Round-1 constants overshoot: Z500 k8–19 145 % (old constants 120 %, no damping 194 %), k20–39 ≈ 180 %,
   k40–60 ≈ 52 %.

## Round-2 procedure

- Nudge target: precomputed 1979–2018 calendar mean (40 donor years, `scripts/build_clean_clim.py`,
  `CLEAN_CLIM_FILE`). Excludes 2019 (tuning year) and later, so neither 2019 nor 2022 sees its own year.
- Same fixed components and same three knobs as Round 1 (mid_damp, T2m and MSLP `var_scale`).
- Tuning set: 2019, ICs 0 / 360 / 720 / 1080, 16 members, 90 d, seed 0.
- Criteria (fixed now): **T2m and MSLP spread/skill = 1** by `var_scale`; **Z500 k8–19 anomaly amplitude = 100 %**
  by `mid_damp`. Everything else (Z500 spread/skill, k1–7 / k20–39 / k40–60 amplitude, band powers) is
  reported, not tuned.
- Candidate from the Round-1 measurements: amplitude ∝ mid_damp^0.8 (120 % at 0.55, 145 % at 0.70, 194 % at 1.0) ⇒
  mid_damp ≈ 0.44; T2m/MSLP spread rises ~0.245 in log per log(mid_damp) through coupling and clean-clim ss gains
  ≈ +0.05 ⇒ T2m ≈ 0.76, MSLP ≈ 3.05. Candidate **E1 = (0.44, 0.76, 3.05)**.
- Freeze rule: keep E1 if pooled T2m and MSLP spread/skill ∈ [0.90, 1.10] and Z500 k8–19 amplitude ∈ [90, 110] %.
  Otherwise one correction step (closed form, same method), then freeze whatever results. No further iteration.
- Test: frozen constants on 2022-01-01 once (`--split test`). This is the **second** test-year evaluation
  (Round 1's D was the first) and is reported as such.


## Round 2 amendment (made after seeing 2019 results; the test year has not been touched in Round 2)

E1 satisfied the pre-registered rule on three ICs (T2m / MSLP spread/skill 1.03 / 1.04; global Z500 k8–19
anomaly amplitude 101 %). A latitude-resolved check then showed that **the global amplitude is dominated by a
tropical over-activity** (Z500 anomaly amplitude 220–390 % of ERA5 within 20°S–20°N, which the draft already
reports as equatorial variance 15x). In the extratropics (30–70°, both hemispheres) the same E1 undershoots:

| Z500 k8–19 anomaly amplitude, member / ERA5, 2019 ICs 0/360/720 | NH 30–70N | SH 30–70S | global |
|---|---|---|---|
| A old constants (0.55) | 104 % | 100 % | 120 % |
| D Round 1 (0.70) | 125 % | 121 % | 146 % |
| E1 Round 2 candidate (0.44) | 85 % | 82 % | 101 % |

The pre-registered global criterion was therefore wrong for the question the paper asks (extratropical weather).
**Amended criterion: mean of NH and SH 30–70° Z500 k8–19 anomaly amplitude = 100 %** (T2m / MSLP spread/skill = 1
unchanged). Closed form from the table: amplitude ∝ mid_damp^0.85 ⇒ mid_damp ≈ 0.54; mid_damp up by 0.44 → 0.54 raises
T2m / MSLP spread by ~5 % through coupling ⇒ T2m ≈ 0.70, MSLP ≈ 2.8. Candidate **E2 = (0.54, 0.70, 2.8)**, run on the
four 2019 ICs; same freeze rule and one correction step at most. The tropical over-activity is a stated limitation,
not tuned. E1 is kept in `results/.../tune2019/` for the record.


## Round 2 result on the tuning year and freeze (recorded before the Round-2 test evaluation)

2019, four ICs pooled, mean over leads 7/14/30/60/90 d, clean 1979–2018 climatology target.

| constants (mid / T2m / MSLP) | spread/skill Z500 / T2m / MSLP | Z500 k8–19 anomaly amplitude NH / SH / mean 30–70° | global k8–19 | tropics k8–19 |
|---|---|---|---|---|
| A old (0.55 / 0.70 / 2.7), 4-donor clim | 0.83 / 0.92 / 0.87 | 103 / 99 / 101 % | 120 % | 258 % |
| D Round 1 (0.70 / 0.72 / 2.9), 4-donor clim | 0.87 / 0.99 / 0.96 | 124 / 120 / 122 % | 146 % | 316 % |
| E1 (0.44 / 0.76 / 3.05), clean clim | 0.87 / 1.03 / 1.03 | 85 / 80 / 83 % | 100 % | 220 % |
| **E2 (0.54 / 0.70 / 2.8), clean clim — frozen** | **0.89 / 0.98 / 0.97** | **100 / 95 / 97 %** | 117 % | 258 % |

Freeze rule (amended): T2m and MSLP spread/skill within 0.90–1.10 ✓ (0.98, 0.97); extratropical k8–19 amplitude within
90–110 % ✓ (97 %). **E2 is frozen: mid_damp 0.54, T2m ×0.70, MSLP ×2.8.** Reported, not tuned: Z500 spread/skill 0.89;
NH k1–7 84 %, k20–39 156 %, k40–60 26 %; tropics 258 %; mid-band full-field 45°N power 0.54 (annual reference).

Reading it: with a clean climatology and an extratropical amplitude criterion the 2019-fitted constants land within
a few percent of the constants that had been set on the 2022 test IC (0.55 / 0.70 / 2.7). The previous test-year tuning
was not overfitted to the year; what differed was the diagnostics used to judge it (see the Round-2 amendment).
Caveats that stay: one tuning year, no seasonal dependence of the constants, tropical amplitude 2.6x ERA5, meso scale
(k20–39) 1.5–1.6x and grid scale (k40–60) ~0.26x in the extratropics.


## Round 2 on the test year (2022-01-01 IC, 16 members; second test-year evaluation) — what actually changed

| run | nudge target | constants (mid / T2m / MSLP) | spread/skill Z500 / T2m / MSLP | ens-mean RMSE lead-mean Z500 dam / T2m K / MSLP hPa | Z500 anomaly amp. k8–19 / k20–39 / k40–60 |
|---|---|---|---|---|---|
| A (paper ensemble re-run) | 4 donor years | 0.55 / 0.70 / 2.7 (set on 2022) | 0.85 / 0.91 / 0.86 | 9.13 / 3.11 / 7.84 | 120 / 182 / 50 % |
| A_clean | **1979–2018 mean** | 0.55 / 0.70 / 2.7 | 0.89 / 0.97 / 0.90 | 8.76 / 2.91 / 7.46 | 118 / 182 / 40 % |
| **E2 (frozen, 2019-fitted)** | 1979–2018 mean | 0.54 / 0.70 / 2.8 | 0.89 / 0.97 / 0.93 | 8.76 / 2.91 / 7.48 | 116 / 182 / 40 % |
| climatology (1979–2018) | — | — | — | 8.16 / 2.56 / 7.13 | — |

**The improvement from the old to the new protocol is caused by the nudge-target climatology, not by the constants.**
Replacing the 4-donor-year target by the 40-year mean changes spread/skill by +0.04 / +0.06 / +0.04 and lowers the ensemble-mean RMSE by
4 – 6 %; changing the constants from the test-tuned to the 2019-fitted values changes nothing beyond noise (A_clean vs E2).
The ensemble mean remains above climatology RMSE for all three fields (+7 % Z500, +14 % T2m, +5 % MSLP). The k40–60 amplitude
fall (50 → 40 %) also comes with the clean target.

Consequences of the climatology fix beyond calibration (see DRAFT §3.1, §3.3, §3.4): deterministic-wrapper amplitude at day 30
55 → 41 %; the S2S ACC computed about the model's own noisy target was inflated for every forecast and every model.
