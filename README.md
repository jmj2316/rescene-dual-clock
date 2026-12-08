# Rescene — code release (v2.0.0)

Code accompanying the paper

> **Rescene: stable century-long climate emulation from a frozen weather model**

(manuscript draft in `docs/DRAFT.md`, figure captions in `docs/FIGURE_CAPTIONS.md`, tuning protocol in `docs/RETUNE_2019.md`).

## What this is

A **strictly frozen** 6-hourly patch-ViT weather backbone (Sonny; 1.5°, 120×240, 69 ERA5 variables) is wrapped in a
0.4 M-parameter corrector:

* a deterministic **slow clock** (0.33 M parameters) that blends the state toward a calendar climatology with a lead-aware
  low-pass weight and damps the grid scale — it carries all of the long-run stability, and on its own it is a damped field;
* a generative **SpectralGenHead** (0.06 M parameters, energy-score trained) that draws a band-limited perturbation from white
  noise, with a radial amplitude envelope fixed to ERA5's measured anomaly spectrum. At inference the perturbation is AR(1)
  in time (ρ = 0.9), low-passed at total wavenumber 20, damped by `mid_damp` for k 8–20 and scaled per variable.

The paper uses this wrapper as a case study in how free-running emulators are evaluated. The release contains everything needed
to regenerate its numbers: the wrapper, the clean 40-year climatology target, the tuning on the last training year, the
trunk-only intervention test, the free runs, and the figures.

### Inference constants

`mid_damp 0.54`, T2m ×0.70, MSLP ×2.8, `--pert_rho 0.9 --pert_kcut 20 --pert_scale 1.0`. They were fitted on **2019, the last
training year**, against a freeze rule written down beforehand (`docs/RETUNE_2019.md`), and then applied unchanged to the 2022 test year. They are
the argparse defaults of `measure_spectral_flux.py`, `make_fig2_day30_fields.py`, `generate_generative_climate_cache.py` and
`compare_generative_vs_s2s.py`. `ensemble_generative_poc.py` defaults to the uncalibrated configuration (`mid_damp 1.0`, empty
`var_scale`) and takes them on the command line, as in `scripts/tune2019_job.sh`.

## What changed since v1.0.0

| | v1.0.0 | v2.0.0 |
|---|---|---|
| inference constants (`mid_damp` / T2m / MSLP) | 0.55 / 0.70 / 2.7, set on the 2022 test initial condition | **0.54 / 0.70 / 2.8**, fitted on 2019 (`scripts/tune2019_*`) |
| nudge-target climatology | mean of 4 random donor years per calendar slot | **1979–2018 mean of 40 years** (`scripts/build_clean_clim.py`, `CLEAN_CLIM_FILE`) |
| ACC reference | the model's own nudge target | 1979–2018 mean (S2S) / WeatherBench-2 1990–2017 (deterministic maps) |
| Fig. 3 | energy-tendency budget | scale response of the trunk: same-date spectra, budget, trunk-only intervention transfer matrices (`scripts/cascade_intervention.py`, `plot_fig3_scale_response.py`, `plot_fig3b_transfer.py`) |
| Fig. 5 | S2S comparison | RMSE and ACC at 25–45 days against IFS, persistence and climatology |
| figure style | 180 mm | 183 mm, Liberation Sans 7 pt, one color per system in every figure (ERA5 black, generative red-orange, deterministic blue, raw trunk light blue, IFS green, persistence yellow, climatology gray), filled-contour maps (`scripts/npj_style.py`) |
| S2S initial conditions | 20 | 24 |
| archive | slow-clock checkpoint | slow-clock **and** generative-head checkpoints |

## What is NOT included

The GitHub bundle contains **code and documentation only**. The Zenodo archive adds the paper, figures, summary results, the two
small checkpoints and logs. You must supply:

| Missing | What it is | How to get it |
|---|---|---|
| `stormer_data_h5df_1.5deg/{train,val,test}/YYYY_NNNN.h5` | ERA5 regridded to 1.5° (120×240), 6-hourly, one HDF5 shard per timestep, 69 variables in the `MODEL_VARIABLES` order of `analog_lrf/config.py` | WeatherBench-2 / ARCO-ERA5, regridded. The upstream `stormer` repo's `stormer/data_preprocessing/` scripts (not copied here) build this layout. |
| `normalization_constants/normalize_{mean,std}.npz`, `normalize_diff_std_6.npz` | per-variable normalization statistics | computed from the training split |
| `wb2_climatology_1990_2017_1.5deg/era5_climatology_1990_2017_240x121_dailymean.nc` | WeatherBench-2 day-of-year climatology, for the deterministic ACC maps | WeatherBench-2 |
| **Sonny EMA-050 checkpoint** (`sonny_checkpoint_ema_epoch_050.pth`) | the frozen backbone; **not trained by any script here** | trained separately with the upstream `stormer` training pipeline |
| `ifs_s2s_npz/ecmwf_2022/` | ECMWF S2S reforecasts converted to npz (only for the S2S comparison) | ECMWF S2S archive; the GRIB→npz converter is **not** in this release |
| `results/clean_clim_1979_2018.npy` (11.6 GB) | the 40-year climatology target | `scripts/build_clean_clim.py` (about 50 min with 32 workers) |
| the 100-year (3.3 GB) and 10-year (1.7 GB) free-run caches | inputs of Fig. 4 | regenerate (steps 4–5 below) |

## Directory map

```
train_rescene_longterm.py          train the deterministic slow clock (frozen trunk)
train_rescene_generative.py        train SpectralGenHead, single-step energy score
train_rescene_generative_ar.py     AR-unrolled variant (learns rho / k-cut / amplitudes)
infer_rescene_longterm.py          deterministic long AR rollout + RMSE; reads CLEAN_CLIM_FILE
compare_stormer_acc.py             ACC / climatology helpers (imported by the figure scripts)

stormer/models/hub/
  rescene_longterm.py              ResceneSimulator, slow clock, spectral losses
  sonny.py                 frozen backbone wrapper
  sonny_b.py               backbone internals (ViT blocks, AdaLN)
  weather_embedding.py             per-variable patch embedding
  geo_padding.py                   GeoCyclicPadding
stormer/data/                      HDF5 dataset + calendar helpers
stormer/utils/ifs_s2s_support.py   S2S npz lookup (only for the IFS comparison)
analog_lrf/config.py               MODEL_VARIABLES (69), DEFAULT_EMA050 path

scripts/paths.py                   every filesystem location, resolved once
scripts/build_clean_clim.py        40-year calendar climatology (the nudge target)
scripts/tune2019_job.sh            one tuning rollout on 2019 (or, with year/split arguments, the 2022 test IC)
scripts/tune2019_run.py            seeded launcher of ensemble_generative_poc.py
scripts/tune2019_eval.py           spread/skill, RMSE, band ratios and anomaly amplitude by band
scripts/cascade_intervention.py    trunk-only intervention test -> transfer matrices
scripts/regen_rescene_10y_caches.py  deterministic 10-year caches with the clean target
scripts/merge_climate_caches.py    union of member-split free runs (the 100-year, 8-member cache)
scripts/npj_style.py               figure style used by every plotting script
scripts/                           the remaining analysis and figure scripts (see the reproduction path)
docs/                              DRAFT.md, FIGURE_CAPTIONS.md, RETUNE_2019.md
LICENSE.stormer-upstream           MIT license of the upstream `stormer` project
```

`stormer/` and `stormer/utils/` have **no `__init__.py`** (implicit namespace packages, Python ≥ 3.3). This matches the upstream
layout; do not add one without checking imports.

## Running

Everything is run from the **repository root** — the scripts do `sys.path.insert(0, ROOT)` themselves, so no installation step is
needed:

```bash
cd <this directory>
python train_rescene_longterm.py --help
python scripts/measure_spectral_flux.py --help
```

### Where the code looks for things

Every filesystem location is resolved in **one** module, `scripts/paths.py`, from environment variables that fall back to
repository-root-relative defaults. No other file hardcodes a data, run or checkpoint path. Set only what you need:

| Variable | Default | What it is |
|---|---|---|
| `RESCENE_ROOT` | the directory containing this README | release root; all other defaults hang off it |
| `RESCENE_DATA_DIR` | `$RESCENE_ROOT/stormer_data_h5df_1.5deg` | ERA5 1.5° HDF5 shards (`train/`, `val/`, `test/`) |
| `RESCENE_NORM_DIR` | `$RESCENE_ROOT/normalization_constants` | `normalize_{mean,std}.npz`, `normalize_diff_std_6.npz` |
| `RESCENE_RESULTS_DIR` | `$RESCENE_ROOT/results` | root of all training / analysis output |
| `RESCENE_RUN_DIR` | `$RESCENE_RESULTS_DIR/rescene_longterm/run_20260722_065457_season_v2` | the trained slow-clock run whose artifacts the figures read (the default name is the run deployed in the paper — **point this at your own run**) |
| `RESCENE_PSF_DIR` | `$RESCENE_RUN_DIR/paper_style_figures` | figure / cache directory inside the run ("`PSF`") |
| `RESCENE_EMA050` | `$RESCENE_RESULTS_DIR/pretrain_lowres/ema_checkpoints/…_ema_epoch_050.pth` | frozen backbone checkpoint; the `--ema_pth` default of the rollout scripts |
| `RESCENE_GEN_CKPT` | `$RESCENE_RESULTS_DIR/rescene_generative/run_20260725_102306_gen_spec_v2/best.pt` | generative head behind every ensemble result (`tune2019_job.sh` reads it) |
| `RESCENE_GEN_AR_CKPT` | `$RESCENE_RESULTS_DIR/rescene_generative/run_20260725_172524_gen_ar_v2/best.pt` | AR-trained head drawn in the Fig. 1 illustration |
| `RESCENE_S2S_JSON` | `$RESCENE_PSF_DIR/gen_vs_s2s_acc.json` | the S2S verification table (step 5 below) |
| `CLEAN_CLIM_FILE` | unset | output of `scripts/build_clean_clim.py`; when set, every rollout uses it as the nudge target |

The defaults above are **illustrative names, not paths that exist anywhere**: the run directory names are those of the models
reported in the paper. Nothing in the code parses them. If you are reproducing from a run directory that already exists on your
disk, do **not** rename or symlink it — point `RESCENE_RUN_DIR` (and, if needed, `RESCENE_RESULTS_DIR`, `RESCENE_PSF_DIR`,
`RESCENE_GEN_CKPT`) at it.

> Historical note: this model was called *Dual-Clock* during development, so run directories, caches and CSV/npz column names
> created before the rename may use `dual_clock` / `dual_*` instead of `rescene` / `rescene_*`; they are otherwise identical and
> are still read correctly (the on-disk `*_dual` / `dual_*` keys were deliberately left unrenamed so old caches keep working).

The measurement / training scripts additionally accept `--root_dir`, `--norm_dir`, `--out_dir`, `--ema_pth` etc., which override the
environment. The `scripts/plot_*.py` figure scripts take **no** path arguments — they read `RESCENE_RUN_DIR` / `RESCENE_PSF_DIR` and
nothing else.

## Reproduction path

Assume a frozen backbone checkpoint at `$EMA` and data in place:

```bash
cd <this directory>
export RESCENE_DATA_DIR=/path/to/stormer_data_h5df_1.5deg
export RESCENE_NORM_DIR=/path/to/normalization_constants

EMA=/path/to/sonny_checkpoint_ema_epoch_050.pth
export RESCENE_EMA050=$EMA          # so --ema_pth can be omitted everywhere
```

### 0. Train the two wrapper stages

```bash
# slow clock — deterministic corrector on the frozen trunk (writes results/rescene_longterm/run_<UTC>_geo_cyclic_season_v2/best.pt)
python train_rescene_longterm.py \
    --ema_pth $EMA \
    --train_years $(seq 2000 2016) --val_years 2019 \
    --max_steps 40 --epochs 5 --samples_per_epoch 512 --batch_size 2 \
    --spec_w 0.2 --season_w 0.5 --mid_w 1.5 --pad_mode geo_cyclic --lr 3e-4

# point every downstream script at that run
export RESCENE_RUN_DIR=$PWD/results/rescene_longterm/run_<UTC>_geo_cyclic_season_v2
SLOW=$RESCENE_RUN_DIR/best.pt
PSF=$RESCENE_RUN_DIR/paper_style_figures

# generative head — single-step energy score, spectral parameterization
python train_rescene_generative.py \
    --ema_pth $EMA --slow_ckpt $SLOW \
    --train_years $(seq 2000 2016) --val_years 2019 \
    --gen_type spectral --n_rad 24 --members 4 --n_z 8 \
    --out_scale 0.7 --spec_pen_w 0.3 --z_blur 5 \
    --epochs 20 --samples_per_epoch 512 --batch_size 2 --lr 3e-4 --seed 0 \
    --run_tag gen_spec_v2

export RESCENE_GEN_CKPT=$PWD/results/rescene_generative/run_<UTC>_gen_spec_v2/best.pt
GEN=$RESCENE_GEN_CKPT
```

(The values after `--out_scale` are the arguments stored in the released `gen_spec_v2` checkpoint's `args.json`; the Zenodo
archive carries it.) `train_rescene_generative_ar.py` is the AR-unrolled alternative; its checkpoint only appears in the Fig. 1
illustration.

### 1. The clean climatology and the tuning on 2019

```bash
# 40-year mean of each of the 1460 calendar slots (about 50 min with 32 workers, 11.6 GB)
python scripts/build_clean_clim.py --workers 32
export CLEAN_CLIM_FILE=$PWD/results/clean_clim_1979_2018.npy

# one tuning rollout per initial condition of 2019 (1 Jan / 1 Apr / 1 Jul / 1 Oct), 16 members, 90 days
for IC in 0 360 720 1080; do
  scripts/tune2019_job.sh 0 E2 $IC 0.54 0.70 2.8
done
python scripts/tune2019_eval.py --tags E2 --ics 0 360 720 1080      # spread/skill, RMSE, band ratios

# test year, frozen constants
scripts/tune2019_job.sh 0 E2_test2022 0 0.54 0.70 2.8 2022 test
python scripts/tune2019_eval.py --tags E2_test2022 --ics 0 --year 2022 --split test
```

`docs/RETUNE_2019.md` lists both tuning rounds, the freeze rule, and the decomposition of the change between v1 and v2 on the test year.

### 2. Deterministic baseline and skill curves

```bash
# long deterministic rollout, raw trunk vs Rescene
python infer_rescene_longterm.py --ema_pth $EMA --slow_ckpt $SLOW \
    --year 2021 --lead_hours 72 168 336 --max_ics 8 \
    --out_json $PSF/infer_rmse.json

# ACC / RMSE vs lead + anomaly maps -> acc_maps/acc_vs_lead.csv
python scripts/analyze_rescene_acc_maps.py --ema_pth $EMA --slow_ckpt $SLOW \
    --year 2022 --max_ics 8 --map_leads 168 336 720 2160

python scripts/regen_rescene_10y_caches.py          # deterministic 10-year caches with the clean target
```

### 3. Figure 2 — the deterministic wrapper is a damped field

```bash
python scripts/make_fig2_day30_fields.py --ema_pth $EMA --slow_ckpt $SLOW --gen_ckpt $GEN \
    --year 2022 --ic 2022_0000.h5 --lead_days 30 --max_lead_days 60 \
    --n_ics 6 --n_members 8            # writes $PSF/fig2_day30_fields.npz

python scripts/plot_skill_vs_climatology.py
```

### 4. Figure 3 — the scale response of the frozen operator

```bash
# per-step spectral energy budget of the full field -> $PSF/spectral_flux.npz
# (the default, --energy_of anomaly, writes spectral_flux_anom.npz: the budget of the anomaly energy)
python scripts/measure_spectral_flux.py --ema_pth $EMA --slow_ckpt $SLOW --gen_ckpt $GEN \
    --year 2022 --ic 2022_0000.h5 --spinup_days 60 --n_steps 240 --n_members 4 --energy_of full

# the calibrated ensemble used for the k-spectrum panels -> $PSF/ensemble_gen_cal.npz
python scripts/ensemble_generative_poc.py --ema_pth $EMA --slow_ckpt $SLOW --gen_ckpt $GEN \
    --year 2022 --ic 2022_0000.h5 --n_members 16 --n_steps 360 \
    --pert_rho 0.9 --pert_kcut 20 --mid_damp 0.54 \
    --var_scale "2m_temperature=0.70,mean_sea_level_pressure=2.8" \
    --out $PSF/ensemble_gen_cal.npz

# trunk-only intervention on 48 ERA5 states of 2019 -> results/rescene_longterm/cascade_intervention/summary_clean.json
python scripts/cascade_intervention.py --n_states 48 --tag clean

python scripts/plot_fig3_scale_response.py   # main Fig. 3
python scripts/plot_fig3b_transfer.py        # transfer-matrix detail
python scripts/plot_fig3_cascade.py          # supplementary Fig. S12 (budget detail)
python scripts/plot_spectral_flux.py         # standalone budget figure
python scripts/plot_phase2_figures.py        # ablation ladder / supplementary
```

### 5. Figures 4 and 5 — climate and forecast quality

```bash
# ERA5 reference caches (nam_sam_eof_cache_v2_10y.npz, mslp_variability_cache_10y.npz)
python scripts/analyze_rescene_variability_maps.py --slow_ckpt $SLOW --stage all
python scripts/generate_rescene_mslp_variability.py --slow_ckpt $SLOW --n_years 10

# 10-year generative free run -> $PSF/gen_climate_cache_10y.npz
python scripts/generate_generative_climate_cache.py --ema_pth $EMA --slow_ckpt $SLOW --gen_ckpt $GEN \
    --year 2022 --ic 2022_0000.h5 --n_years 10 --n_members 4 --save_every 4

# 100 years, 8 members: two 4-member runs with different --seed, merged
python scripts/merge_climate_caches.py run_a.npz run_b.npz --out $PSF/gen_climate_100y.npz

python scripts/plot_fig4_climate.py                 # main Fig. 4 (delete fig4_climate_cache.npz when an input cache changes)
python scripts/plot_generative_climate_figures.py   # variability / stability panels
python scripts/plot_blocking_figure.py              # Tibaldi-Molteni blocking

# writes ONE table -> $PSF/gen_vs_s2s_acc.json (RMSE + CRPS + spread + ACC), 24 initial conditions
python scripts/compare_generative_vs_s2s.py --ema_pth $EMA --slow_ckpt $SLOW --gen_ckpt $GEN \
    --year 2022 --lead_days 25 30 35 40 45 --n_ics 24 --n_members 8 \
    --ifs_npz_dir ifs_s2s_npz/ecmwf_2022

python scripts/plot_fig5_forecast.py     # main Fig. 5
python scripts/plot_s2s_honest.py        # RMSE-versus-activity argument alone
python scripts/plot_gen_vs_s2s.py        # RMSE / CRPS panels
```

All three S2S figure scripts read the **same single file**, `$PSF/gen_vs_s2s_acc.json` — the `--out` default of
`compare_generative_vs_s2s.py`, exposed as `S2S_JSON` in `scripts/paths.py` and overridable with `$RESCENE_S2S_JSON`.

### 6. Figure 1, supplementary figures and analyses

```bash
python scripts/plot_fig1_schematic.py              # main Fig. 1
python scripts/plot_rescene_architecture.py
python scripts/plot_generative_architecture.py     # Fig. S1
python scripts/measure_lowfreq_memory.py --slow_ckpt $SLOW --mode SAM \
    --out $PSF/lowfreq_memory_SAM.npz
python scripts/plot_annular_mechanism.py
python scripts/eval_annular_modes.py
python scripts/plot_nudge_relaxation.py            # needs gen_10y_{weak,relax03,relax06,relax09}.npz
python scripts/plot_leadcenter_phase.py            # needs a leadcenter_sweep/ directory
```

`plot_nudge_relaxation.py` and `plot_leadcenter_phase.py` consume parameter sweeps produced by re-running
`generate_generative_climate_cache.py` (`--nudge_relax_beta 0.0/0.3/0.6/0.9`) and `analyze_rescene_acc_maps.py`
(`--lead_center …`); the sweep driver shell scripts are not part of this release. Figs. S9 and S10 were produced with the
four-donor-year nudge target (stated in their captions).

## Known rough edges

* **The figure scripts take no path arguments.** `scripts/plot_*.py` read the run directory from `RESCENE_RUN_DIR` /
  `RESCENE_PSF_DIR`; there is no `--run` flag.
* **`xformers` is a hard requirement** of the backbone (`sonny_b.py` uses `memory_efficient_attention`); it is CUDA-only,
  so the backbone cannot be imported on a CPU-only machine.
* Some comments in `stormer/models/hub/sonny_b.py` are in Korean.
* `ensemble_generative_poc.py` seeds torch (`--seed`) but not Python's `random`, which `_doy_clim_norm` uses to draw the four donor
  years when `CLEAN_CLIM_FILE` is unset. `tune2019_run.py` seeds it (`random.seed(0)`) so that tuning runs with the four-donor-year
  target are comparable; with `CLEAN_CLIM_FILE` set the target is deterministic and the launcher makes no difference.

## License

This release is **MIT licensed** (`LICENSE`, © 2026 Minjong Cheon).

The backbone and data-loading code under `stormer/` derive from the **stormer** project, which is also MIT licensed
(`LICENSE.stormer-upstream`, © 2024 Tung Nguyen); that notice is retained and must be kept in any redistribution. No individual
source file carries a license header.

## Citation

Machine-readable metadata is in `CITATION.cff` (GitHub renders a "Cite this repository" button from it) and `.zenodo.json`.
Please cite both the archived software record and the paper.
