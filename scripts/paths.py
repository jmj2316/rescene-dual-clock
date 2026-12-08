"""Central path resolution for the Rescene code release.

Every location the analysis / figure scripts need is resolved here, once, from
environment variables that fall back to repository-root-relative defaults.  No
other module in this release should hardcode a run directory, a data directory
or a checkpoint path.

Environment variables (all optional; each takes an absolute or relative path)::

  RESCENE_ROOT         release root (the directory containing this ``scripts/``)
                       default: the parent of this file's directory
  RESCENE_DATA_DIR     ERA5 1.5 deg HDF5 shards, ``{train,val,test}/YYYY_NNNN.h5``
                       default: $RESCENE_ROOT/stormer_data_h5df_1.5deg
  RESCENE_NORM_DIR     ``normalize_{mean,std}.npz`` / ``normalize_diff_std_6.npz``
                       default: $RESCENE_ROOT/normalization_constants
  RESCENE_RESULTS_DIR  root of all training / analysis outputs
                       default: $RESCENE_ROOT/results
  RESCENE_RUN_DIR      the trained slow-clock run whose artifacts the figures use
                       default: $RESCENE_RESULTS_DIR/rescene_longterm/
                                run_20260722_065457_season_v2
                       (that name is the run of the model reported in the paper;
                       it is a placeholder here and will not exist in a fresh
                       checkout, because ``train_rescene_longterm.py`` stamps each
                       run with its own UTC timestamp and ``--run_tag``.  Point
                       this variable at your own run directory rather than
                       renaming or symlinking it.)
  RESCENE_PSF_DIR      figure / cache directory inside the run
                       default: $RESCENE_RUN_DIR/paper_style_figures
  RESCENE_EMA050       frozen Sonny EMA-050 backbone checkpoint
                       default: $RESCENE_RESULTS_DIR/pretrain_lowres/
                                ema_checkpoints/<run>/…_ema_epoch_050.pth
  RESCENE_GEN_CKPT     generative head (SpectralGenHead) used for every reported
                       ensemble result: ``train_rescene_generative.py --gen_type spectral``
                       default: $RESCENE_RESULTS_DIR/rescene_generative/
                                run_20260725_102306_gen_spec_v2/best.pt
  RESCENE_GEN_AR_CKPT  AR-trained head drawn in the Fig. 1 illustration
                       (``train_rescene_generative_ar.py``)
                       default: $RESCENE_RESULTS_DIR/rescene_generative/
                                run_20260725_172524_gen_ar_v2/best.pt
  RESCENE_S2S_JSON     the S2S verification table written by
                       ``scripts/compare_generative_vs_s2s.py`` and read by
                       ``plot_fig5_forecast.py`` / ``plot_s2s_honest.py`` /
                       ``plot_gen_vs_s2s.py``
                       default: $RESCENE_PSF_DIR/gen_vs_s2s_acc.json

Usage::

    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))   # scripts/
    from paths import PSF, NORM_DIR
"""

from __future__ import annotations

import os
from pathlib import Path

__all__ = [
    "ROOT",
    "DATA_DIR",
    "NORM_DIR",
    "RESULTS_DIR",
    "RUN_DIR",
    "PSF",
    "EMA050",
    "GEN_CKPT",
    "GEN_AR_CKPT",
    "S2S_JSON",
]


def _env_path(var: str, default: Path) -> Path:
    """Return ``$var`` as an absolute Path, or ``default`` if unset/empty."""
    val = os.environ.get(var, "").strip()
    return Path(val).expanduser().resolve() if val else default


#: Release root — the directory holding ``scripts/``, ``stormer/``, ``analog_lrf/``.
ROOT = _env_path("RESCENE_ROOT", Path(__file__).resolve().parents[1])

#: ERA5 1.5 deg HDF5 shards (``train/``, ``val/``, ``test/``).
DATA_DIR = _env_path("RESCENE_DATA_DIR", ROOT / "stormer_data_h5df_1.5deg")

#: Per-variable normalization statistics.
NORM_DIR = _env_path("RESCENE_NORM_DIR", ROOT / "normalization_constants")

#: Root of all training / analysis outputs.
RESULTS_DIR = _env_path("RESCENE_RESULTS_DIR", ROOT / "results")

#: The slow-clock run directory whose artifacts every figure script reads.
RUN_DIR = _env_path(
    "RESCENE_RUN_DIR",
    RESULTS_DIR / "rescene_longterm" / "run_20260722_065457_season_v2",
)

#: Figure / cache directory inside the run ("paper style figures").
PSF = _env_path("RESCENE_PSF_DIR", RUN_DIR / "paper_style_figures")

#: Frozen Sonny backbone checkpoint (not produced by any script here).
EMA050 = _env_path(
    "RESCENE_EMA050",
    RESULTS_DIR
    / "pretrain_lowres"
    / "ema_checkpoints"
    / "pretrain_one_step_lowres_sonny_1.5deg_120x240"
    / "sonny_checkpoint_ema_epoch_050.pth",
)

#: Generative head behind every ensemble result in the paper (single-step energy-score
#: training; the AR(1) time correlation is imposed at inference, ``--pert_rho 0.9``).
GEN_CKPT = _env_path(
    "RESCENE_GEN_CKPT",
    RESULTS_DIR / "rescene_generative" / "run_20260725_102306_gen_spec_v2" / "best.pt",
)

#: AR-trained head, used only for the example perturbation drawn in Fig. 1.
GEN_AR_CKPT = _env_path(
    "RESCENE_GEN_AR_CKPT",
    RESULTS_DIR / "rescene_generative" / "run_20260725_172524_gen_ar_v2" / "best.pt",
)

#: Canonical S2S verification table (RMSE + CRPS + ACC in one file).
#: Historically this script was run twice under two names — ``gen_vs_s2s.json``
#: (before the ACC/persistence columns existed) and ``gen_vs_s2s_acc.json``.
#: There is now exactly one output file and one name; ``gen_vs_s2s_acc.json``
#: is it, and its contents are a superset of the old ``gen_vs_s2s.json``.
S2S_JSON = _env_path("RESCENE_S2S_JSON", PSF / "gen_vs_s2s_acc.json")
