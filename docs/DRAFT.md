## 3. Results

*Section order follows the five main figures. Fig 1 is the method; §3.1–§3.5 are Figs 2–5 plus the
mirror-image negative result.*

### 3.1 The deterministic wrapper is a damped field, not a forecast (Fig 2)
ACC ≈ 0 beyond ~3 days for Z500/MSLP and RMSESS ≈ 0; daily variability 40 % of ERA5; interannual
variability ~2 %; blocking 0.02 % of days (1 % of observed). Stable for decades, but not a simulator.
Shown directly at day 30 against the WeatherBench-2 1990–2017 climatology (the same reference the ACC
uses, *not* the model's own conditioning climatology, which would be circular): the deterministic
anomaly retains 56 % of the observed amplitude, and the loss is scale-selective — 43 % of planetary,
35 % of synoptic, 26 % of small-scale — while a generative member holds 106 / 111 / 169 %. Neither has
day-30 phase skill (ACC 0.03–0.09); the question at this range is whether the *statistics* are right,
and that is what the deterministic model gets wrong.

### 3.2 The cascade, measured directly (headline, Fig 3)
*Indirect evidence.* The perturbation supplies **no power above k ≈ 20** by construction, yet the run
sustains 0.85–2.0 × ERA5 power for k ≥ 20 across 90 days. Band-resolved 45° N Z500 power relative to
ERA5, day 7 → 90: large (k 1–7) 1.21/1.36/0.58, mid (k 8–19) 1.16/0.85/0.94, small (k ≥ 20)
1.79/1.99/0.85. Ten-year time-mean: planetary 1.55, synoptic 0.79, mid 1.06, small 1.52, total
variance 1.27 × ERA5; slope −6.4 vs ERA5 −4.3; k ≥ 40 only 0.10 × — the cut is at 20 and the cascade
does not fully refill the very smallest scales. Ablation (Fig S2): CNN head 79×, spectral
head with *learnable* envelope 126×, envelope fixed to ERA5 8.0×, + AR(1) 25×, + large-scale-only
injection 2.8×, + amplitude calibration 2.0×. This is a correlation: we force large scales and the
small scales come out right.

*Direct measurement (Fig 3c–f).* The claim can be settled rather than inferred. Each 6-h step decomposes
**exactly** into three increments,

  x_{t+1} − x_t = [frozen trunk] + [slow clock] + [generative perturbation],

so the area-weighted Z500 energy tendency of each term is measurable band by band in total
wavenumber, T_term(k) = ⟨E_k(x + δ_term) − E_k(x)⟩. Averaged over 240 steps × 4 members after a
60-day spin-up (m² s⁻² per 6 h):

| band | frozen trunk | slow clock | perturbation | net | trunk T/E (per 6 h) |
|---|---|---|---|---|---|
| k 1–7 (planetary) | +4.60 × 10⁸ | −7.39 × 10⁹ | +6.92 × 10⁹ | −3.0 × 10⁶ | 0.0019 |
| k 8–19 (synoptic) | +2.11 × 10⁸ | −1.57 × 10⁹ | +1.36 × 10⁹ | −8.6 × 10⁵ | 0.098 |
| k 20–39 (meso) | +2.31 × 10⁷ | −1.01 × 10⁸ | +7.79 × 10⁷ | −1.2 × 10⁵ | 0.105 |
| **k 40–60 (grid)** | **+5.43 × 10⁶** | −5.62 × 10⁶ | **+1.94 × 10⁵** | +2.5 × 10³ | **0.466** |

At the smallest resolved scales the frozen trunk is the **dominant energy source**, exceeding the
perturbation by a factor of **28**, and its input is balanced to 0.05 % by the slow clock's
dissipation — a statistically stationary small-scale budget in which the *learned* wrapper only
dissipates and the *frozen* operator only supplies. Because energy is injected at k ≤ 20 and emerges
as a trunk source at k ≥ 40, the transfer is a forward cascade, not retained initial power: the run
has been integrating freely for 60 days when the measurement begins, so any k ≥ 40 power present at
t = 0 is long gone. Fig 3d shows the crossover explicitly — going from k = 25 to k = 60 the
perturbation tendency falls by three orders of magnitude while the trunk tendency *rises*.

*Ruling out uniform amplification.* The trunk term is positive in **every** band, so the budget in
absolute units is by itself compatible with a trivial explanation: an operator that simply amplifies
whatever it is given. That alternative makes a sharp prediction — the *fractional* growth rate
T(k)/E(k) would be the same at every scale. It is not (last column, Fig 3e). The trunk grows the grid
band **247 × faster** than the planetary band (0.466 vs 0.0019 per 6 h), rising monotonically through
the synoptic and mesoscale bands. The operator is not amplifying the field; it is preferentially
filling the scales that carry the least energy — the signature of a downscale transfer.

*What is still not established.* A strict spectral flux Π(k), i.e. the rate at which energy crosses a
given wavenumber, would require a triad decomposition of the trunk's nonlinear terms, which is not
accessible for a black-box network. We therefore claim a measured *scale-selective small-scale energy
source in the frozen operator*, not a triad-resolved flux.

With that caveat stated, this is the paper's central claim, and it is a measurement rather than an
interpretation: an autoregressive neural weather model trained only on 6-hour prediction has learned
an operator that sustains small-scale variance it is never forced at, which is why it can be run for
climate-length integrations at all.

### 3.3 The free run produces a realistic climate (Fig 4)
Daily σ: Z500 126 %, MSLP 130 % of ERA5, pattern r 0.89/0.92 (deterministic: 40 %, r ≈ 1.00 — right
pattern, no amplitude). Anomaly σ 106 %, decorrelation 2.2 d. Blocking 3.52 % vs ERA5 4.31 % (82 %,
r = 0.82) vs deterministic 0.02 %. Annual-maximum T2m: the deterministic run has **zero**
year-to-year spread in the extremes; the generative run restores 0.8–3.8 × ERA5 depending on region,
with 20-year return levels still 3–6 K low in the mid-latitudes.

### 3.4 Calibration, and why the subseasonal RMSE comparison misleads (Fig 5)
Spread/skill 0.78–0.97 for Z500/T2m/MSLP from day 7 to day 90; CRPS saturates; Z500 rank histograms
near-flat with a mild low-rank bias.

**Subseasonal verification.**
RMSE ordering (Z500, 30 d): climatology 885 < generative ens-mean 921 < IFS 1122 < persistence 1159 —
i.e. **by anomaly amplitude**. Damping our own member toward the ensemble mean lowers RMSE from
12.0 to 9.1 dam while adding nothing. Under ACC the ranking reverses: persistence +0.231,
IFS +0.204, generative +0.101. Only Q700 is a genuine win (+0.33 vs IFS +0.25 at all leads).
**We therefore withdraw any RMSE-based claim of beating IFS.**

**Century-scale stability** (Fig 4j–k).
A 100-year, 8-member free run — 146 100 steps, a fresh perturbation injected at every one — shows
**no detectable drift**: the trend in ensemble-mean annual global T2m is +0.008 ± 0.014 K/100 y
(95 % CI), first-decade mean 278.978 K against last-decade 278.994 K, and the trend is linear
(−0.00 K/100 y over the first half, +0.02 over the second). Z500 field σ is unchanged.

The −0.70 K/100 y we previously reported was estimated by regressing ten annual means and does not
survive the longer integration; it was sampling noise, not drift. This is the value to quote.

*Interannual variability is a genuine shortfall.* Detrended annual-mean global T2m has σ = 0.053 K in
the run against 0.115 K in ERA5 1979–2019 — **46 % of observed**. The likely cause is structural: the
69-variable state carries no sea-surface temperature, so the emulator has no ocean and therefore no
ENSO, which supplies most of the observed interannual signal. Atmospheric internal variability alone
plausibly accounts for roughly the half we reproduce.

### 3.5 The frozen operator has no intraseasonal memory (the mirror-image result)

The cascade result has a mirror image. Annular modes are *not* reproduced, and a systematic search
shows why. After removing the seasonal cycle, ERA5's NAM/SAM PCs have e-folding times of 9 d and 5 d
and their EOF1 explains 8 %/7 % of daily variance. Across every configuration we tried, our runs
explain only 4–5 % — the leading mode is never well separated — and the persistence/pattern pair
trades off monotonically:

| configuration | NAM r | SAM r | PC e-folding |
|---|---|---|---|
| ERA5 | — | — | 9 d / 5 d |
| strong forcing + slow (ρ = 0.99) noise, k ≤ 8 | −0.15 | +0.03 | 15 d |
| slow noise restricted to zonal m ≤ 3 | −0.20 | −0.16 | 4 d |
| weak forcing (×0.5), no relaxation | **+0.78** | −0.40 | 1 d |
| + nudge relaxed at k ≤ 8, β = 0.3 | +0.41 | **+0.90** | 2 d |
| + nudge relaxed at k ≤ 8, β = 0.6 | −0.06 | +0.02 | 4 d |

Three things follow. (i) With weak forcing the *model's own dynamics* produce a recognisable annular
pattern (NAM r = +0.78; the deterministic run gives +0.55), so the structure is latent in the frozen
operator. (ii) Injecting slow large-scale noise, whether isotropic or zonally restricted, produces a
persistent pattern that is **not** the annular mode and swamps the dynamical signal. (iii) Relaxing
the climatology nudge at large scales raises persistence exactly as intended (1 → 2 → 4 d as
β = 0 → 0.3 → 0.6) at negligible climate cost (annual-mean T2m σ 0.010 → 0.014 K, drift ≈ 0 K/100 y
up to β = 0.6; β = 0.9 drifts), **but what persists is the model's own large-scale bias, not physical
low-frequency variability** — the pattern correlation decays toward zero as β grows.

A direct experiment identifies the cause. Starting from eight real ERA5 states with a strong SAM
anomaly, the **frozen trunk alone reproduces the observed decay** (composite e-folding 5 d, same as
ERA5); adding the deterministic slow clock halves it to 2 d. The missing memory is therefore imposed
by the climatology nudge, not absent from the backbone. Undoing the nudge *only along the observed
NAM/SAM directions* (two directions out of 28 800) restores the mode amplitude from 47 % to 90 % of
ERA5 and the lag-1 autocorrelation from 0.19 to 0.88 at negligible climate cost (annual-mean T2m σ
0.012–0.013 K over 10 years, versus 0.028 K for band-wide relaxation and a multi-kelvin drift when a
whole wavenumber band is released). But week-scale memory is still absent (lag-10 0.05 versus 0.30 in
ERA5), and removing the restoring force completely (β = 1) makes the mode diverge — amplitude 23× ERA5
with lag-30 autocorrelation 0.95, i.e. a random walk in that subspace.

Two caveats are essential. First, because the targeted relaxation uses the *observed* EOF directions,
the resulting pattern correlation (≈ 0.97) is circular by construction and is **not** evidence that
the model generates annular variability; the experiment measures what the nudge suppresses. Second,
the deployed configuration therefore keeps β = 0 and we report the annular-mode deficiency as a
limitation, not a solved problem.

The net statement is sharper than "the model has no low-frequency variability": *the frozen operator
sustains an imposed annular anomaly at the observed rate, the damping required for climate-length
stability removes it, and no configuration we found recovers week-scale memory without losing the
restoring force.*

Tropical variability fails separately: equatorial variance is 15 × ERA5 with an east/west
propagation ratio of 1.02 (ERA5: 2.77) — undirected noise rather than propagating waves.

## 4. Discussion
- The cascade result and what it does and does not imply about "MLWP as simulators".
- Why proper scores misbehave for free-running emulators; relation to the spectral-CRPS fixes in
  NeuralGCM, AIFS-CRPS and FourCastNet 3.
- Our perturbation is, structurally, SKEB (Berner et al. 2009): AR(1) spectral coefficients with a
  prescribed variance envelope and wavenumber truncation. The novel part is *refusing to learn it*.
- Practical case: amortising a backbone an institution already owns, vs training a cheap emulator
  from scratch (LUCIE).

## 5. Limitations
Single backbone; single 10-year run (100-year and 16-member runs in progress); inference-time tuned
constants without cross-validation; imperfect spatial selectivity (tropics too active); smallest
scales under-powered; annular modes not reproduced (shown in §3.5 to be a property of the frozen
operator, not only of the nudge); tropical wave propagation absent.

**No forced response, and none is possible by construction.** The slow clock anchors every step to a
*static* day-of-year climatology estimated from the training years. That anchor is what buys
century-scale stability, and it is also what forbids any long-term trend: the system has no mechanism —
no CO₂ pathway, no evolving SST, no external forcing of any kind — by which the global mean could
drift away from its target, and the nudge would oppose it if it tried. The correct behaviour for this
configuration is therefore a **stationary** climate, and the drift we report is *error*, not signal:
the ideal value is 0 K/100 y and we measure −0.70. Real ERA5 warms ~2 K per century over 1979–2022;
this emulator does not reproduce that and should not be read as attempting to — measured against the
same ERA5 record, observations warm at +1.92 K/100 y and the run trends at +0.008. It emulates
historical variability around a fixed climate, not a changing one. Adapting the design for projection would mean
replacing the static climatology target with a forced one — a different experiment, and an open one.

## 6. Claims checklist (from RELATED_WORK.md §6.2)
- [ ] No "first"/"novel" for frozen-backbone + generative wrapper — cite SDL, ArchesWeatherGen, GenEPS, DEF, HENS, ACE2S.
- [ ] No "beats IFS" in any RMSE-only form.
- [ ] No "SOTA"; FCN3/GenCast/AIFS own medium range, ACE2/LUCIE own climate length.
- [ ] No novelty claim for AR(1) spectral perturbations — cite SKEB.
- [ ] Say "individual members are weather; the ensemble mean is climatology".
- [ ] State tropical over-activity up front.
- [ ] Say "emulation of historical variability", not "climate model".
