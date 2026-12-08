# Rescene: stable century-long climate emulation from a frozen weather model

## Abstract

Machine-learning weather models now match or exceed operational numerical prediction in the medium range, but when they are run
freely for years they drift, blow up or lose their variability, and dedicated climate emulators are expensive to train. Here we
present Rescene, a 0.4 M-parameter wrapper that turns a frozen 1.5°, 6-hourly, 69-variable weather model into a stochastic climate
emulator. A deterministic slow clock anchors the frozen model to a calendar climatology, and a band-limited AR(1) perturbation,
whose spectral envelope is fixed to the observed anomaly spectrum, restores the weather that anchoring removes. A 100-year,
8-member Rescene run shows no detectable drift (−0.004 ± 0.014 K per 100 years), and on the 2022 test year the 16-member
ensemble is calibrated (spread/skill 0.89, 0.97 and 0.93 for Z500, T2m and MSLP) with an extratropical synoptic amplitude of 97%
of ERA5 on the tuning year. The free run reproduces the geography of day-to-day variability (pattern correlation 0.83 for Z500)
and 71% of the observed blocking frequency, where the deterministic wrapper alone has none. Interventions on the frozen operator
show a scale-local, approximately linear response in which Z500 perturbations grow upscale 6–14 times more than downscale per
6 h. All constants are fitted on a training year against a rule declared beforehand, and we show that common evaluation
shortcuts would have overstated variability and skill. Rescene makes an existing weather model usable for century-long
ensembles at negligible training cost.

## Introduction

Large ensembles of century-long climate simulations underpin the study of internal variability, extremes and their changes,
but physics-based climate models make such ensembles expensive. Machine-learning weather models offer a fast alternative: trained
on reanalysis to step the atmosphere forward by 6 h, models such as FourCastNet (Pathak et al. 2022), Pangu-Weather (Bi et al. 2023)
and GraphCast (Lam et al. 2023) now match or exceed operational numerical weather prediction in the medium range, and
probabilistic versions such as GenCast (Price et al. 2025) and AIFS-CRPS (Lang et al. 2026) produce skillful ensembles.

Extending these models from days to decades is not straightforward. When rolled out autoregressively for a year, current AI
weather models either blow up, drift away from the observed climate or lose their seasonal cycle (Lehmann et al. 2026), and
deterministic data-driven models are generally unsuited to long-term climate statistics without additional constraints
(Chattopadhyay et al. 2023). Their forecasts are also smoother than the atmosphere (Bonavita 2024), so a long deterministic run
underestimates variability. Dedicated climate emulators solve the stability problem by training new models for the task: ACE and
ACE2 (Watt-Meyer et al. 2023; Watt-Meyer et al. 2025), LUCIE (Guan et al. 2025), Spherical DYffusion (Cachay et al. 2024) and the
hybrid NeuralGCM (Kochkov et al. 2024) run stably for decades to a century, but each requires training a new model, and the largest
probabilistic models need hundreds to thousands of accelerators (Bonev et al. 2025).

A cheaper route is to reuse a trained weather model. Recent work converts frozen or lightly adapted deterministic models into
ensemble systems by adding a small learned stochastic component, such as SDL (Schreck et al. 2025), ArchesWeatherGen (Couairon et al.
2026), GenEPS (Nai et al. 2025), DEF (Millard et al. 2025), HENS (Mahesh et al. 2025) and ACE2S (Perkins et al. 2025), and
ArchesWeatherGen has recently been run at climate length (Singh et al. 2026). Two obstacles remain for a frozen model run freely for a
century. First, the model must be kept on the observed climate without retraining it. Second, the stochastic term must create
realistic weather without corrupting the small scales: proper scores such as the energy score are far more sensitive to the mean
than to the variance and dependence structure (Gneiting & Raftery 2007; Pinson & Tastu 2013), so a learned noise model can place
spread at the grid scale at little cost, which has led to scale-aware losses for operational ensembles (Lang et al. 2025). Numerical
weather prediction faced the same problem and solved it with stochastic physics whose patterns have a prescribed spectrum and
temporal correlation (Buizza et al. 1999; Shutts 2005; Berner et al. 2009).

Evaluating a free-running emulator brings its own difficulty. Forecast metrics—the root-mean-square error (RMSE), the anomaly
correlation coefficient (ACC) about a climatology and spectra of full fields—assume that the reference is independent of the system
under test, that errors lie mostly in the signal and that one initial condition in one season is representative. An emulator that
is pulled toward a calendar climatology at every step violates all three, so its evaluation needs a protocol of its own.

Here we present Rescene, a wrapper that turns a frozen weather model into a stable, calibrated stochastic climate emulator with
0.4 M trainable parameters (Fig. 1). A deterministic slow clock anchors the large scales to a calendar climatology, and a
band-limited AR(1) perturbation in the tradition of stochastic kinetic-energy backscatter, with an envelope fixed to the observed
ERA5 anomaly spectrum (Hersbach et al. 2020), restores the weather. We show that Rescene runs for a century without drift, produces a
calibrated ensemble and a realistic climate of variability and blocking, and we use interventions on the frozen operator to show how
it responds across scales. All inference constants are fitted on a training year against a rule written down beforehand, the
anchoring climatology is a 40-year mean, and every reference used for verification is independent of the system; we quantify how
much the usual shortcuts would have changed the results.

## Results

### Rescene restores the weather that anchoring removes

Rescene splits each 6-h step of the frozen backbone into a low-pass and a high-pass part (Fig. 1a). The slow clock blends the
low-pass part toward a calendar climatology and damps the grid scale, which makes the free run stable; the generative head then adds
a perturbation drawn from white noise, shaped by a radial envelope fixed to ERA5 (Fig. 1b), band-limited at total wavenumber 20
(Fig. 1c) and correlated in time (Methods).

The slow clock alone is stable for decades but has little variability. Beyond day 3 its ACC is at most 0.12 (Z500 0.08–0.12, MSLP
0.00–0.06), and its RMSE skill score relative to climatology is −3% to −5% for Z500 and −0.6% to −2% for MSLP (Supplementary
Fig. S11); moving the lead-aware blend center at inference trades ACC against stability without retraining (Supplementary
Fig. S7). Its day-to-day variability is 13% of ERA5 for Z500 (MSLP 14%, storm tracks 12–13%) with the correct spatial pattern
(r = 0.99), its interannual variability is 1.6% of ERA5, and it produces no blocked day (ERA5 4.3%).

The stochastic perturbation restores this lost amplitude (Fig. 2). Against the WeatherBench-2 1990–2017 climatology (Rasp et al. 2024),
the deterministic anomaly at day 30 retains 41% of the observed amplitude, and the loss is scale-selective: 22% of the planetary, 13%
of the synoptic and 15% of the small-scale amplitude remain. A Rescene member holds 95%, 114% and 178%. Neither has phase skill at
day 30 (ACC 0.03–0.09); at this range what matters is whether the statistics are right, and the perturbation is what makes them right.

### A band-limited perturbation and the scale response of the frozen operator

How the perturbation is built decides whether the free run stays realistic at small scales. Letting the network learn the noise
envelope under the energy score raises Z500 power at k ≥ 20 to 79–126 times ERA5 at day 30 (Supplementary Fig. S2). Fixing the
envelope to the measured ERA5 anomaly spectrum reduces this to 8.0 times, and injecting only at large and synoptic scales together
with amplitude calibration brings it to 2.2 times.

Rescene supplies no power above k ≈ 20 by construction. Against ERA5 of the same dates (Z500 zonal power averaged over 35, 45 and 55° N,
two members, 2022-01-01 initial condition; Fig. 3a,b), the spectrum follows ERA5 to zonal wavenumber ≈ 25 and falls steeply beyond
it. Band power relative to ERA5 at days 7, 30 and 90 is 0.89, 0.58 and 0.64 for the planetary band (wavenumbers 1–7), 1.13, 0.90 and
0.52 for the synoptic band (8–19), and 1.23, 1.49 and 1.56 for wavenumbers ≥ 20, which splits into 1.3–1.7 times ERA5 at 20–39 and
0.12 (day 7), then 0.01–0.02 (day 14 onward) of ERA5 at 40–60. In terms of the anomaly (member minus climatology), the Z500 amplitude
relative to ERA5 is 98% at k 1–7, 116% at k 8–19, 182% at k 20–39 and 40% at k 40–60 (global, total wavenumber). Against an
annual-mean reference spectrum at 45° N, the small-scale ratio at day 7 reads 1.8 instead of 1.2, because the reference mixes
seasons (Supplementary Fig. S3). Over 30–70° of either hemisphere the k 8–19 amplitude is 97% on the 2019 tuning data, the quantity
the constants were fitted to, while the tropics are too active (2.6 times ERA5 at k 8–19 within 20° of the equator).

Each 6-h step decomposes exactly into the frozen trunk, the slow clock and the perturbation, so the area-weighted Z500 energy
tendency of each term can be measured per band (Fig. 3c, Supplementary Fig. S12 and Supplementary Table S1). At the smallest resolved
scales the trunk is the dominant source (27.7 times the perturbation at k 40–60), balanced by the slow clock's dissipation. This is a
tendency of full-field energy rather than a flux: the full-field band energy at k ≥ 20 is mostly the stationary part of the field
(87–100% at k 20–60, from a quadratic decomposition over five anomaly scalings); repeating the budget on anomalies gives the same
signs (k 40–60: trunk +5.6 × 10⁶, slow clock −6.0 × 10⁶, perturbation +2.9 × 10⁵ m² s⁻² per 6 h) and a trunk-to-perturbation ratio
of 19. Because a positive trunk term and a negative slow-clock term of equal size balance in any stationary state, the budget alone
cannot separate transfer from the forced scales from restoration of each scale toward its own level.

We therefore perturb the input of the trunk alone with 48 ERA5 states of 2019 and measure the response energy in each band relative
to the energy injected in a source band (Fig. 3d–i, Supplementary Table S2 and Methods). Three results follow. First, the response is
close to linear for the downscale and diagonal entries and superlinear toward the largest scales: across amplitude factors s = 0.5–2,
the diagonal varies by at most 14% (median 10%) and the downscale entries by at most 21% (k 20–39 → k 40–60: 0.074–0.077, 4%),
whereas the weak upscale entries into k 1–7 grow with amplitude (k 40–60 → k 1–7: 0.062 → 0.134; k 20–39 → k 1–7: 0.041 → 0.075).
Second, downscale transfer is local and weak: from planetary scales the response at k ≥ 40 is 0.06% of the injected energy per 6 h and
0.7% after five days, and each step to the next smaller band moves 2–8% of a perturbation per 6 h. Third, the upscale response
dominates. For every adjacent pair of bands, the upscale entry is 5.7 (k 1–7 / 8–19), 13.8 (8–19 / 20–39) and 7.0 (20–39 / 40–60)
times the downscale one at 6 h, and 19–230 times after five days: a small-scale perturbation grows into a larger-scale one, the
error-growth behavior expected of a good weather model. For wind energy at 500 hPa the transfer is nearly symmetric (up/down ratio
0.5–1.6 at 6 h) and forward-biased at the largest scales within a day (k 1–7 → 8–19: 0.86 against 0.33 at 24 h). The frozen trunk thus
acts as an approximately linear, scale-local operator, consistent with a perturbation confined to k ≤ 20 being injected at every
step without driving the grid scale.

### A realistic climate for a century

The Rescene free run reproduces the observed variability and its geography (Fig. 4). Measured as the area mean of the pixel standard
deviation, its day-to-day variability is 120% of ERA5 for Z500 and 128% for MSLP, with pattern correlations of 0.83 and 0.78. As an
area-weighted RMS of the pixel standard deviation, the Z500 anomaly (four-harmonic seasonal cycle removed) is 99% of ERA5 globally and
86% over 30–70° N (8.1 and 9.0 dam against 8.2 and 10.5 dam), against 13% for the deterministic run. The 1/e decorrelation time of
the anomaly is 2.5 days for a member against 3.3 days in ERA5 (3.0 days over 30–70° N) and 2.3 days for the deterministic run, and the
seasonal-mean Northern Hemisphere circulation follows ERA5 (Supplementary Fig. S5).

Blocking, which the deterministic wrapper never produces, occurs on 3.07% of days in the Rescene run against 4.31% in ERA5 (71%;
longitudinal pattern correlation 0.81) under the two-dimensional Tibaldi–Molteni index (Tibaldi & Molteni 1990). For annual-maximum
T2m, the deterministic run has no year-to-year spread at all, while Rescene gives 0.9–3.8 times ERA5 depending on region, with 20-year
return levels 3.6–5.9 K low over Northern Hemisphere midlatitude land (Europe −5.9 K), 1 K high in the tropics and 4 K high in the
Southern Hemisphere midlatitudes.

A 100-year, 8-member Rescene run—146 100 steps, with a fresh perturbation injected at every step—shows no detectable drift (Fig. 4j,k).
The trend in ensemble-mean annual global T2m is −0.004 ± 0.014 K per 100 years (95% confidence interval −0.018 to +0.010 K), the
first-decade mean is 278.956 K against 278.957 K for the last decade, and the trend is flat in both halves (+0.013 ± 0.043 K per 100
years over years 1–50 and −0.004 ± 0.039 K over years 51–100). Per-member trends lie between −0.033 and +0.024 K per 100 years, and the
Z500 field standard deviation is unchanged (3272.5 in the first decade and 3273.1 in the last).

### Calibrated ensembles

For the 2022-01-01 initial condition with 16 members, the spread/skill ratio from day 7 to day 90 is 0.87–0.91 for Z500, 0.94–1.02
for T2m and 0.83–1.04 for MSLP (Fig. 5a); the ensemble is overdispersive at day 1 (2.4 for Z500 and MSLP) and day 3 (1.3). CRPS
saturates rather than drifting (Fig. 5b), the Z500 rank histograms are close to flat (lowest bin 0.094 against 0.059 at day 7; Fig. 5c),
and the ensemble-mean RMSE stays bounded over 90 days (Supplementary Fig. S4).

At subseasonal leads (2022, 24 initial conditions × 8 members, leads of 25–45 days), the Rescene ensemble mean has a lower Z500 RMSE
than the ECMWF IFS and persistence: at day 30 it is 872 m² s⁻², against 1122 for the IFS, 1160 for persistence and 809 for the
1979–2018 climatology (Fig. 5d), and the ensemble mean is also below the IFS for T850, MSLP and Q700 (Supplementary Fig. S8). Because RMSE
rewards forecasts with less activity—damping a member toward the ensemble mean lowers its RMSE from 11.7 to 8.9 dam (Fig. 5e)—we
also report the ACC about the 1979–2018 climatology, which is below 0.11 for every system and lead (Fig. 5f,g): for Z500 at day 30 it
is +0.026 for the Rescene ensemble mean, +0.033 for the IFS and +0.072 for persistence, and for Q700 +0.058, +0.104 and +0.075.

### An evaluation protocol for free-running emulators

Rescene's evaluation protocol removes couplings between the emulator and its references; Table 1 lists each evaluation choice we
corrected and how much it changed the reported numbers. The anchoring climatology matters most: a target built from four random donor years carries
its own sampling noise and inflates the deterministic day-to-day variability from 13% to 40% of ERA5. Taking the ACC about the
model's own conditioning climatology inflates every forecast's ACC, including the IFS and persistence (Z500 at day 30: +0.20 for the
IFS and +0.23 for persistence) and creates an apparent Q700 advantage (+0.33 against +0.25 for the IFS) that disappears against the
clean climatology. Full-field band energy is dominated by the stationary field, global anomaly amplitude hides the tropical overshoot,
and the constants and scores depend on the season of the initial condition. Fitting the constants on 2019 with a clean target and a
regional criterion gives values within 4% of those set earlier on the test initial condition.

**Table 1 | Evaluation choices before and after correction in the Rescene protocol.**

| # | Evaluation choice | Before correction | After correction | Cause and evidence |
|---|---|---|---|---|
| 1 | Anchoring climatology from 4 random donor years | Day-to-day σ of the deterministic wrapper 40% of ERA5; day-30 amplitude 56%; blocking 0.02% | **13%**; **41%**; **0** | The target carries about ¼ of a weather anomaly as noise, independent at every 6-h slot |
| 1b | Same, ensemble | Ensemble-mean RMSE 9.13 / 3.11 / 7.84 (Z500 dam, T2m K, MSLP hPa); spread/skill 0.85 / 0.91 / 0.86 | 8.76 / 2.91 / 7.46; 0.89 / 0.97 / 0.90 at **identical constants** | Changing the constants alone (test-tuned → 2019-fitted) alters nothing beyond noise |
| 2 | ACC about the model's own conditioning climatology | Z500, 30 days: Rescene +0.10, IFS +0.20, persistence +0.23; Q700 +0.33 against IFS +0.25 | +0.03, +0.03, +0.07; Q700 +0.06 against IFS +0.10 | An error shared by forecast and verification anomalies inflates every ACC |
| 3 | Full-field band energy for budgets and gains | Self-gain below 1 read as restoring; a net-zero budget read as balance | Stationary part is 87–100% of the energy at k 20–60 | Quadratic decomposition over five anomaly scalings; anomalies and difference fields remove it |
| 4 | Global anomaly amplitude as a calibration target | k 8–19: 101% for `mid_damp` 0.44 | NH / SH 30–70°: 85 / 80%; tropics 220% (258% at `mid_damp` 0.54) | Tropical overactivity (Z500 2.6 times ERA5 at 20° S–20° N) dominates the global number |
| 5 | One initial condition, one season, an annual-mean reference spectrum at one latitude | Mid-band power 0.86 times ERA5 (1 January, 45° N, annual-mean reference) | 0.44–0.86 across four seasons at the same constants; for the frozen constants 0.38–0.76 per initial condition (0.54 pooled) against that reference, but **0.88 (full field) / 0.84 (anomaly)** against ERA5 of the same dates averaged over 35–55° N | The stationary part is only 3% of midlatitude zonal power there, so the difference comes from the reference and the latitude |
| 6 | Single draw of a stochastic reference | ACC (Z500, MSLP) from one draw of the four-donor target | Seed-to-seed σ **0.044** over three draws and 8 initial conditions; T2m shift +0.02–0.05 is systematic | Sampling noise exceeds the difference between targets in 8 of 12 Z500 and MSLP lead cases |
| 7 | Tuning on the verification year | Constants set on the 2022 test initial condition: 0.55 / 0.70 / 2.7 | Refit on 2019: **0.54 / 0.70 / 2.8** | The refit lands within 4% of the test-tuned values |

### The climatology anchor sets the intraseasonal memory

The anchor that gives Rescene its stability also sets its intraseasonal memory. After removal of the seasonal cycle, the ERA5 NAM and
SAM principal components have e-folding times of 9 and 5 days, and their leading EOFs explain 8% and 7% of daily variance; the leading
EOF of the deployed run explains 3% and 4%, with pattern correlations of +0.05 and +0.10 with ERA5 (Supplementary Fig. S6). Starting
from eight ERA5 states with a strong SAM anomaly, the frozen trunk alone reproduces the observed decay (composite e-folding time 5
days, as in ERA5), and adding the slow clock halves it to 2 days (Supplementary Fig. S10), so the memory is set by the anchor rather
than missing from the backbone. Undoing the nudge only along the observed NAM and SAM directions restores the mode amplitude from 47%
to 90% of ERA5 and the lag-1 autocorrelation from 0.19 to 0.88 at negligible climate cost (annual-mean T2m standard deviation
0.012–0.013 K over 10 years), and relaxing the nudge at large scales raises persistence from 1 to 2 and 4 days for β = 0.3 and 0.6
(Supplementary Fig. S9 and Supplementary Table S3). Because the targeted relaxation uses the observed EOF directions, its pattern
correlation (≈ 0.97) is circular by construction, and the deployed configuration keeps β = 0.

## Discussion

Rescene shows that an existing weather model, kept frozen, can be turned into a stable and calibrated climate emulator with 0.4 M
trainable parameters, 0.06 M of them in the stochastic part, and one calibration step on a training year. This reuses the training
investment of the weather model instead of repeating it for a dedicated climate emulator (Guan et al. 2025; Watt-Meyer et al. 2025),
and the wrapper does not depend on the internals of the backbone beyond its 6-h step.

Two design choices carry the result. The slow clock provides stability by anchoring only the large scales, and the perturbation
restores weather without corrupting the small scales because its envelope is prescribed from the observed anomaly spectrum and its
injection is band-limited, as in stochastic kinetic-energy backscatter (Berner et al. 2009). Learning the envelope under the energy
score instead raises small-scale power 79–126 times above ERA5, because most modes live at small scales. The interventions are
consistent with this design: the frozen trunk responds locally in scale and mostly upscale, and upscale growth exceeds downscale
transfer by 5.7–13.8 times per 6 h in Z500, so energy injected at k ≤ 20 is not carried to the grid scale by the trunk.

The evaluation protocol is as much a part of the method as the model. Taking every reference climatology from data the system was not
anchored to, reporting anomaly quantities and difference fields, resolving metrics by region before tuning to them, fitting constants
on a training year against a rule declared first, and reporting the spread of scores over repeated draws changed several numbers in
Table 1 by more than their uncertainty, and the same rules apply to any emulator that is anchored or nudged.

Rescene emulates historical atmospheric variability around a fixed climate; its static anchor gives century-scale stability and, by
construction, no forced response. Its measured limits are an overactive tropics (equatorial variance 15 times ERA5, east/west
propagation ratio 1.02 against 2.77), interannual variability of annual-mean global T2m at 49% of ERA5 in the absence of an ocean
state, and no subseasonal skill (all ACC < 0.11 at 25–45 days, IFS included), measured with one backbone and constants fitted on one
year. A forced anchor, with a CO₂ pathway and evolving sea-surface temperature, is the next step toward projections.

## Methods

### Frozen backbone and slow clock

The trunk is a frozen autoregressive transformer (Sonny, derived from the Stormer code base; Nguyen et al. 2024) with a 6-h
step on a 120 × 240 grid with 69 channels; none of its weights is updated. The slow clock (0.33 M parameters) is a deterministic
corrector that splits each trunk output into a low-pass and a high-pass part, blends the low-pass part toward a calendar-climatology
target with a weight that depends on lead time and day of year, and damps the grid scale of the high-pass part; it carries all of the
long-run stability. It is trained by autoregressive unrolling over 10 days with mean-squared-error, seasonal and spectral loss terms
(Supplementary Fig. S1).

### Generative perturbation

The perturbation is generated in spectral space from white noise shaped by a radial amplitude envelope fixed to the measured anomaly
spectrum of ERA5 (not learned), a smooth learned spatial mask and per-variable amplitudes (0.06 M trainable parameters, trained for a
single step with the energy score and a high-pass penalty). At inference it is AR(1) in time (ρ = 0.9), low-passed at total wavenumber
20 with a cosine taper of 4, damped by a factor `mid_damp` for k 8–20 and scaled per variable.

**Anchoring climatology.** The climatology toward which the slow clock is pulled is the 1979–2018 mean of each of the 1460 calendar
slots, precomputed once from 40 donor years. Averaging only four randomly drawn donor years per slot changes the results materially
(Table 1, row 1).

### Data splits and inference constants

Training covers 1979–2019, validation 2020 and testing 2021–2022 (2021 is not used). The generative head was trained on 2000–2016 and
its checkpoint selected on 2019. The three inference constants (`mid_damp` and the T2m and MSLP amplitudes) were fitted on 2019, the
last training year, with initial conditions on 1 January, 1 April, 1 July and 1 October, 16 members and 90 days, against a freeze rule
written down before the runs: T2m and MSLP spread/skill within 0.90–1.10, and the mean of the Northern and Southern Hemisphere 30–70°
Z500 k 8–19 anomaly amplitudes within 90–110%. The fitted values are `mid_damp` 0.54, T2m × 0.70 and MSLP × 2.8. The 2022-01-01 initial
condition was then evaluated with the frozen constants, twice in total including the first tuning round (Supplementary Information,
tuning protocol).

### Metrics

Anomaly amplitude is the band power (total wavenumber, √cos φ weighting) of the field minus the climatology for members, divided by
the same quantity for ERA5 and expressed as an amplitude ratio. The spread/skill ratio is the area-weighted ensemble spread divided by
the ensemble-mean RMSE. ACC is always taken about a climatology that does not depend on the system under test: the 1979–2018 mean for
the subseasonal comparison and the WeatherBench-2 1990–2017 climatology for the deterministic maps. Blocking uses the two-dimensional
Tibaldi–Molteni index.

### Energy budget

For each term (trunk, slow clock, perturbation), the area-weighted Z500 energy tendency per band is T(k) = ⟨E_k(x + δ) − E_k(x)⟩,
where δ is the increment of that term in one 6-h step; it is accumulated over 240 steps and 4 members after a 60-day spin-up and
expressed in m² s⁻² per 6 h. The anomaly version replaces the field by its departure from the climatology. With a four-donor-year
target, the anomaly budget does not close (net −11% of the slow-clock term at k 40–60, against −0.7% with the clean target), because
the target's sampling noise leaks into the baseline.

### Trunk-only intervention

The input of the trunk alone (no slow clock, no perturbation) is perturbed with 48 ERA5 states of 2019, with anomalies taken about the
1979–2018 climatology; the same analysis with a four-donor-year climatology changes entries by 1–9% in the median and by at most 18%.
For a band B of total wavenumber and a factor s ∈ {0.5, 0.75, 1.25, 1.5, 2}, the climatological anomaly inside B is multiplied by s in
all 69 channels at once, x′ = x + (s − 1)·BP_B(x − clim), so that everything outside B is untouched and any change of the output
outside B is caused by the change inside B. The trunk is rolled out 1–20 steps beside an unperturbed control. The transfer
M[target ← source, τ] is the energy of the response (the difference of the two trajectories) in the target band divided by the energy
of the injected perturbation in the source band; both are squared norms of difference fields, so M carries no cross-term with the
stationary field. A limiter that pulls each scale back to a fixed level would make M fall with |s − 1|; it does not. 95% bootstrap
intervals over the 48 states have half-widths of at most 0.045 at 6 h (90th percentile 0.023) and 0.137 at 24 h (90th percentile
0.104) for entries above 0.05. Wind energy uses u and v at 500 hPa.

### Free runs and subseasonal verification

The 10-year free run uses one member from the 2022-01-01 initial condition; the 100-year run uses eight members, generated as two
four-member runs with different seeds. The subseasonal comparison uses 24 initial conditions in 2022 with 8 members at leads of 25–45
days, against ECMWF IFS forecasts from the S2S database, persistence and the 1979–2018 climatology.

## Data availability

ERA5 is available from the Copernicus Climate Change Service. The WeatherBench-2 climatology and the ECMWF S2S forecasts are publicly
available. Summary results for every figure and table are included in the Rescene v2.0.0 archive.

## Code availability

The Rescene code, the slow-clock and generative-head weights and all summary results are released as Rescene v2.0.0.

## Supplementary tables

**Supplementary Table S1 | Z500 energy tendency of one 6-h step by band** (area-weighted, full field; 60-day spin-up, 240 steps
× 4 members; m² s⁻² per 6 h).

| Band | Frozen trunk | Slow clock | Perturbation | Net | Trunk T/E (per 6 h) |
|---|---|---|---|---|---|
| k 1–7 | +3.71 × 10⁸ | −7.52 × 10⁹ | +7.13 × 10⁹ | −1.6 × 10⁷ | 0.0015 |
| k 8–19 | +2.03 × 10⁸ | −1.57 × 10⁹ | +1.37 × 10⁹ | −4.1 × 10⁵ | 0.099 |
| k 20–39 | +2.40 × 10⁷ | −1.04 × 10⁸ | +7.98 × 10⁷ | −6.5 × 10⁴ | 0.108 |
| **k 40–60** | **+5.36 × 10⁶** | −5.55 × 10⁶ | **+1.94 × 10⁵** | +2.2 × 10³ | **0.472** |

**Supplementary Table S2 | Trunk-only transfer of Z500 energy**, response energy in the target band divided by the injected energy
in the source band.

| Lead and source band | → k 1–7 | → k 8–19 | → k 20–39 | → k 40–60 |
|---|---|---|---|---|
| **6 h**, from k 1–7 | 0.91 | 0.026 | 0.003 | 0.0006 |
| from k 8–19 | 0.15 | 0.74 | 0.020 | 0.003 |
| from k 20–39 | 0.07 | 0.28 | 0.53 | **0.077** |
| from k 40–60 | 0.12 | 0.12 | 0.54 | 0.60 |
| **24 h**, from k 1–7 | 0.94 | 0.17 | 0.016 | 0.002 |
| from k 8–19 | 0.92 | 0.75 | 0.087 | 0.013 |
| from k 20–39 | 0.63 | 1.42 | 0.44 | **0.105** |
| from k 40–60 | 0.49 | 1.03 | 0.64 | 0.45 |

**Supplementary Table S3 | Annular-mode pattern correlation and persistence across configurations.**

| Configuration | NAM r | SAM r | PC e-folding |
|---|---|---|---|
| ERA5 | — | — | 9 days / 5 days |
| Strong forcing + slow (ρ = 0.99) noise, k ≤ 8 | −0.15 | +0.03 | 15 days |
| Slow noise restricted to zonal m ≤ 3 | −0.20 | −0.16 | 4 days |
| Weak forcing (× 0.5), no relaxation | **+0.78** | −0.40 | 1 day |
| + nudge relaxed at k ≤ 8, β = 0.3 | +0.41 | **+0.90** | 2 days |
| + nudge relaxed at k ≤ 8, β = 0.6 | −0.06 | +0.02 | 4 days |
