# Figure legends

All figures are drawn at final size (183 mm double column, Liberation Sans 7 pt, bold lower-case panel letters). Colors are the same
in every figure: ERA5 black, generative ensemble red-orange, deterministic wrapper blue, raw frozen trunk light blue, ECMWF IFS green,
persistence yellow, climatology gray. The climatology reference for every anomaly and ACC is the 1979–2018 calendar mean unless a legend
states WeatherBench-2 1990–2017. Constants: `mid_damp` 0.54, T2m × 0.70, MSLP × 2.8, fitted on 2019. Test initial condition: 2022-01-01,
16 members.

## Main figures

**Fig. 1 | Rescene: a frozen weather model with a 0.4 M-parameter wrapper.** **a**, One 6-h step. The input state x_t (69 variables on a
120 × 240 grid; Z500 in front, T2m, MSLP and Q700 behind) passes through the frozen backbone (light blue; patch embedding, transformer
blocks and output head; not trained) and is split by a blur (k = 9) into a low-pass part LP and a residual HP. The slow clock (blue;
0.33 M parameters, deterministic) blends LP toward the calendar climatology with a weight α(h) that depends on lead and day of year, and
passes HP through FiLM, a 1 × 1 convolution, a CNN and spectral damping. The generative head (0.06 M parameters; red-orange, learned;
gray, fixed) shapes white noise z with the radial amplitude envelope A_v(k), the spatial mask m and amplitudes a_v, the band limit B and
an AR(1) time correlation; the mask is conditioned on the slow-clock output (dashed). The sum is one ensemble member y_(t+1), which
becomes the next input. **b**, The radial amplitude envelope A_v(k) for Z500, T2m and MSLP (dark to light), fixed to the measured ERA5
anomaly spectrum; the dotted line marks the cut-off at k = 20. **c**, Gain of the band-limiting operator B: 1 below k = 8, 0.54 for k
8–20 and a cosine taper to zero at k = 24. The perturbation is AR(1) in time (ρ = 0.9) with per-variable amplitudes s_v (T2m × 0.70,
MSLP × 2.8).
*Source:* `scripts/plot_fig1_schematic.py`.

**Fig. 2 | The Rescene perturbation restores the amplitude that anchoring removes.** **a–d**, Z500 anomaly at day 30 from the 2022-01-01 initial condition relative to
the WeatherBench-2 1990–2017 climatology for ERA5 (**a**), the deterministic wrapper (**b**), one generative member (**c**) and the ensemble
mean (**d**); amplitudes below each map are for this initial condition. **e**, Anomaly amplitude by scale at day 30 as a percentage of ERA5
for the deterministic wrapper (blue) and a generative member (red-orange), mean over six initial conditions with 95% intervals (Student t,
5 degrees of freedom): 22%, 13% and 15% for the deterministic wrapper and 95%, 114% and 178% for a member at total wavenumbers 1–7, 8–19
and ≥ 20. The dashed line marks ERA5. **f**, Anomaly correlation against lead for the deterministic wrapper (blue, solid) and the raw
trunk (light blue, dashed) for Z500 (circles), MSLP (triangles) and T2m (squares), mean of eight initial conditions. Beyond day 3 the
wrapper's ACC is 0.08–0.12 for Z500 and 0.00–0.06 for MSLP; T2m keeps about 0.4 from the seasonal cycle.
*Source:* `fig2_day30_fields.npz`, `acc_maps/acc_vs_lead.csv`, `scripts/plot_skill_vs_climatology.py`.

**Fig. 3 | The frozen operator responds locally in scale.** **a**, Z500 zonal spectrum averaged over 35, 45 and 55° N in a day-90 window
for two generative members (red-orange) and ERA5 of the same dates (black), 2022-01-01 initial condition; the dashed line marks the
perturbation cut-off (k = 20). **b**, Band power relative to ERA5 of the same dates against lead for wavenumbers 1–7, 8–19 and ≥ 20 (light
to dark). **c**, Magnitude of the Z500 energy tendency of one 6-h step by band for the frozen trunk (light blue), the slow clock (blue)
and the perturbation (red-orange); open symbols are negative. Area-weighted full-field energy, m² s⁻² per 6 h, 60-day spin-up, 240 steps
and 4 members; the trunk exceeds the perturbation 28-fold at k ≥ 40. This is a tendency of full-field energy, not a flux. **d–f**,
Transfer M[target ← source] from trunk-only interventions on 48 ERA5 states of 2019, for Z500 at 6 h (**d**) and 24 h (**e**) and for wind
energy (u and v at 500 hPa) at 24 h (**f**): the anomaly in the source band is scaled by s ∈ {0.5, 0.75, 1.25, 1.5, 2} in all channels,
the trunk is rolled out beside an unperturbed control, and M is the response energy in the target band divided by the injected energy in
the source band (values in Supplementary Table S2). 95% bootstrap half-widths for Z500 entries above 0.05 are at most 0.045 at 6 h and
0.137 at 24 h. **g**, Ratio of upscale to downscale transfer for adjacent bands, for Z500 (black) and wind energy (purple) at 6 h (filled)
and 24 h (open). **h**, Amplitude dependence at 6 h, M(s)/M(0.5), for a downscale (light blue), a diagonal (gray) and two upscale (purple)
transfers; the downscale and diagonal entries change by at most 21%, and the transfer from k 40–60 to k 1–7 doubles. **i**, Adjacent-band
transfers against lead, downscale (light blue) and upscale (purple).
*Source:* `ensemble_gen_cal.npz`, `spectral_flux.npz`, `cascade_intervention/summary_clean.json`, `scripts/plot_fig3_scale_response.py`.

**Fig. 4 | Rescene produces a realistic climate for a century.** **a–f**, Day-to-day standard deviation of Z500 (**a–c**) and MSLP (**d–f**)
in the 10-year free run (one member) and ERA5 2010–2019 after removal of a four-harmonic seasonal cycle; **c** and **f** compare the two
point by point (pattern correlations 0.83 and 0.78; amplitude, the area mean of the pixel standard deviation, 120% and 128% of ERA5).
**g**, Blocking frequency by longitude (two-dimensional Tibaldi–Molteni index) for ERA5 (black), the generative run (red-orange) and the
deterministic wrapper (blue, dashed; no blocked day); shading marks the Euro-Atlantic and Pacific sectors. **h**, Sector means. **i**,
Comparison by longitude (pattern correlation 0.81; frequency 71% of ERA5). **j**, Global-mean T2m of a 100-year, 8-member free run: annual
range over the members (shading), 5-daily ensemble mean (thin line) and annual mean (thick line). **k**, Annual-mean anomaly with the
linear trend and its 95% confidence band: −4 ± 14 mK per 100 years.
*Source:* `gen_climate_cache_10y.npz`, `gen_climate_100y.npz`, `nam_sam_eof_cache_v2_10y.npz`, `scripts/plot_fig4_climate.py`.

**Fig. 5 | Rescene ensembles are calibrated.** **a**, Ratio of ensemble spread to ensemble-mean RMSE
against lead for Z500, T2m and MSLP (dark to light), 2022-01-01 initial condition, 16 members; the dashed line marks a calibrated
ensemble. **b**, CRPS relative to its value at day 90. **c**, Rank histograms of ERA5 among the members for Z500 at days 7, 30 and 90
(light to dark); the dashed line marks a flat histogram. **d**, Z500 RMSE of the generative ensemble mean (red-orange), ECMWF IFS (green),
persistence (yellow) and the 1979–2018 climatology (gray) for 24 initial conditions in 2022 with 8 members. **e**, RMSE of a generative
member whose anomaly is damped toward the ensemble mean by a factor α, at days 30 and 90. **f**, Z500 ACC against lead about the 1979–2018
climatology for the same systems and a single generative member (dashed). **g**, ACC at day 30 by variable. All ACC values are below 0.11.
*Source:* `ensemble_gen_cal.npz`, `gen_vs_s2s_acc.json`, `scripts/plot_fig5_forecast.py`.

## Supplementary figures

**Fig. S1 | Architecture detail.** **a**, Slow-clock modules: the low-pass path blends LP toward the climatology LP_c with a weight
α(h) conditioned on lead and day of year, y_LP = (1 − α)LP + αLP_c, and the high-pass path applies FiLM, a 1 × 1 convolution, a CNN and
spectral damping; their sum is the slow-clock output y_LP + HP′. **b**, Training and ensemble rollout: the frozen trunk (light blue) is
never updated, the slow clock (blue) is trained by unrolling for 10 days with mean-squared-error, seasonal and spectral loss terms, and
the generative head (red-orange) is trained single-step with the energy score plus a high-pass penalty. In the rollout, each member
feeds back its own state with fresh noise at every 6-h step (100 years = 146 100 steps).
*Source:* `scripts/plot_generative_architecture.py`.

**Fig. S2 | Learning the noise envelope causes the grid-scale blow-up.** Z500 power at k ≥ 20 at day 30 relative to ERA5 (45° N,
annual-mean reference) across the sequence of designs, top to bottom: CNN head 79, CNN with fixes 34, spectral head with a learned envelope
126, envelope fixed to ERA5 8.0, plus AR(1) 25.5, plus large-scale-only injection 2.8, plus amplitude calibration 2.2 (final, filled
symbol). The line marks ERA5.
*Source:* `scripts/plot_phase2_figures.py`.

**Fig. S3 | Spectral detail against an annual-mean reference.** **a**, Z500 spectrum at 45° N of a generative member at day 90 (red-orange)
and the annual-mean ERA5 spectrum (black). **b**, Band power relative to that reference against lead for wavenumbers 1–7, 8–19 and ≥ 20
(light to dark). With the annual-mean reference the small-scale ratio at day 7 is 1.8, against 1.2 for ERA5 of the same dates (Fig. 3b).
*Source:* `scripts/plot_phase2_figures.py`.

**Fig. S4 | Stability over 90 days.** **a**, Ensemble-mean RMSE relative to day 90 for Z500, T2m and MSLP (dark to light). **b**, Z500 field
standard deviation of a generative member against lead (2022-01-01 initial condition).
*Source:* `scripts/plot_phase2_figures.py`.

**Fig. S5 | Seasonal-mean 500 hPa circulation.** Northern Hemisphere seasonal-mean Z500 north of 20° N in ERA5 (**a–d**) and in the
10-year generative run (**e–h**) for December–February, March–May, June–August and September–November.
*Source:* `scripts/plot_generative_climate_figures.py`.

**Fig. S6 | Annular-mode patterns.** Leading EOF of daily Z500 anomalies (three-harmonic seasonal cycle removed) north of 20° N
(NAM) and south of 20° S (SAM) in ERA5 (**a**, **b**) and in the 10-year generative run (**c**, **d**). The leading EOF explains 8% and
7% of the variance in ERA5 and 3% and 4% in the run; pattern correlations with ERA5 are +0.05 (NAM) and +0.10 (SAM).
*Source:* `scripts/plot_generative_climate_figures.py`.

**Fig. S7 | Trade-off between ACC and stability of the deterministic wrapper.** ACC (**a–c**) and RMSE (**d–f**) of Z500, T2m and MSLP
against lead when the lead-aware blend center is changed at inference without retraining, from the trained value 4.5 (light blue) to 8.0
(dark blue); the raw trunk (light blue, dashed) and climatology (gray, dotted) are shown for reference.
*Source:* `scripts/plot_leadcenter_phase.py`.

**Fig. S8 | RMSE and CRPS at 25–45 days.** RMSE of Z500, T850, MSLP and Q700 for the generative ensemble mean (red-orange, thick), a
single generative member (red-orange, dotted), the deterministic wrapper (blue), ECMWF IFS (green) and climatology (gray, dashed)
(**a–d**), and CRPS of the generative ensemble (**e–h**); 24 initial conditions in 2022, 8 members.
*Source:* `scripts/plot_gen_vs_s2s.py`.

**Fig. S9 | Relaxing the climatology nudge.** Ten-year free runs with a fraction β of the large-scale nudge undone (k ≤ 8), β = 0, 0.3
and 0.6 (light to dark): global-mean T2m (**a**), standard deviation of the annual-mean global T2m (**b**), and annular-mode e-folding
time (top) and pattern correlation with ERA5 (bottom) for NAM (solid) and SAM (dashed), with the ERA5 e-folding times in black (**c**).
These runs use the four-donor-year nudge target.
*Source:* `scripts/plot_nudge_relaxation.py`.

**Fig. S10 | The climatology nudge removes intraseasonal memory.** **a**, Composite decay of a strong SAM anomaly from eight ERA5 initial
states for ERA5 (black), the frozen trunk alone (light blue) and the trunk with the slow clock (blue), with ±1 standard error shading: the
trunk alone follows ERA5 (e-folding time 5 days in both), and adding the slow clock halves it to 2 days. **b**, NAM-index amplitude and
**c**, NAM-index autocorrelation when the nudge is undone only along the observed NAM and SAM directions (red-orange, light to dark for
β = 0, 0.8 and 1.0): the mode amplitude rises from 47% to 90% of ERA5 and the lag-1 autocorrelation from 0.19 to 0.88, while week-scale
memory stays absent (lag-10 autocorrelation 0.05 against 0.30); removing the restoring force entirely (β = 1) makes the mode diverge
(amplitude 23 times ERA5, lag-30 autocorrelation 0.95). The relaxation in **b** and **c** uses
the observed EOF directions, so its pattern correlation is circular by construction; the experiment measures what the nudge suppresses.
Four-donor-year nudge target.
*Source:* `scripts/plot_annular_mechanism.py`.

**Fig. S11 | RMSE skill score against climatology.** 1 − RMSE/RMSE_clim for the deterministic wrapper (blue, solid) and the raw trunk
(light blue, dashed) for Z500, MSLP and T2m, mean of eight initial conditions; beyond day 3 the wrapper lies at −0.03 to −0.05 for Z500 and
−0.01 to −0.02 for MSLP. Raw-trunk values below the axis are marked at its lower edge.
*Source:* `scripts/plot_skill_vs_climatology.py`.

**Fig. S12 | Energy-budget detail.** **a**, Magnitude of the Z500 energy tendency of each term against total wavenumber: frozen trunk
(light blue), slow clock (blue) and perturbation (red-orange). **b**, The trunk and |perturbation| terms above the cut-off. **c**,
Fractional growth T(k)/E(k) of the trunk by band; the dashed line is a uniform amplifier. **d**, Band totals; open symbols are negative,
and the trunk exceeds the perturbation 28-fold at k ≥ 40. Full-field energy, as in Fig. 3c.
*Source:* `scripts/plot_fig3_cascade.py`.
