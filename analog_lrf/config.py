"""Experiment configuration for Sonny analog long-range forecasting."""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

# Every filesystem location in this release is resolved once, in scripts/paths.py,
# from $RESCENE_* environment variables with repo-root-relative defaults.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_ROOT / "scripts"))
from paths import DATA_DIR, EMA050, NORM_DIR, RESULTS_DIR  # noqa: E402

# Checkpoint variable order (matches EMA-050 training / compare_stormer_vs_stormbreaker5_rmse.py).
MODEL_VARIABLES: List[str] = [
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "2m_temperature",
    "mean_sea_level_pressure",
    "geopotential_50",
    "geopotential_100",
    "geopotential_150",
    "geopotential_200",
    "geopotential_250",
    "geopotential_300",
    "geopotential_400",
    "geopotential_500",
    "geopotential_600",
    "geopotential_700",
    "geopotential_850",
    "geopotential_925",
    "geopotential_1000",
    "u_component_of_wind_50",
    "u_component_of_wind_100",
    "u_component_of_wind_150",
    "u_component_of_wind_200",
    "u_component_of_wind_250",
    "u_component_of_wind_300",
    "u_component_of_wind_400",
    "u_component_of_wind_500",
    "u_component_of_wind_600",
    "u_component_of_wind_700",
    "u_component_of_wind_850",
    "u_component_of_wind_925",
    "u_component_of_wind_1000",
    "v_component_of_wind_50",
    "v_component_of_wind_100",
    "v_component_of_wind_150",
    "v_component_of_wind_200",
    "v_component_of_wind_250",
    "v_component_of_wind_300",
    "v_component_of_wind_400",
    "v_component_of_wind_500",
    "v_component_of_wind_600",
    "v_component_of_wind_700",
    "v_component_of_wind_850",
    "v_component_of_wind_925",
    "v_component_of_wind_1000",
    "temperature_50",
    "temperature_100",
    "temperature_150",
    "temperature_200",
    "temperature_250",
    "temperature_300",
    "temperature_400",
    "temperature_500",
    "temperature_600",
    "temperature_700",
    "temperature_850",
    "temperature_925",
    "temperature_1000",
    "specific_humidity_50",
    "specific_humidity_100",
    "specific_humidity_150",
    "specific_humidity_200",
    "specific_humidity_250",
    "specific_humidity_300",
    "specific_humidity_400",
    "specific_humidity_500",
    "specific_humidity_600",
    "specific_humidity_700",
    "specific_humidity_850",
    "specific_humidity_925",
    "specific_humidity_1000",
]

# AnEn raw-variable search / RMSE eval subset.
ANEN_VARIABLES: List[str] = [
    "geopotential_500",
    "temperature_850",
    "2m_temperature",
    "mean_sea_level_pressure",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
]

EVAL_VARIABLES: List[str] = list(ANEN_VARIABLES)

LEAD_TIME_LABELS: Dict[str, int] = {
    "1wk": 168,
    "2wk": 336,
    "1mo": 720,
    "3mo": 2160,
    "6mo": 4320,
}

# Frozen Stormbreaker-5 backbone. Default: <repo root>/results/pretrain_lowres/…;
# override with $RESCENE_EMA050 (or pass --ema_pth).
DEFAULT_EMA050 = str(EMA050)


@dataclasses.dataclass
class AnalogLRFConfig:
    root_dir: str = str(DATA_DIR)
    norm_dir: str = str(NORM_DIR)
    ema_ckpt: str = DEFAULT_EMA050
    index_dir: str = str(RESULTS_DIR / "analog_lrf" / "ema050_index")
    output_dir: str = str(RESULTS_DIR / "analog_lrf" / "ema050_eval")
    train_years: List[int] = dataclasses.field(default_factory=lambda: list(range(1979, 2019)))
    test_years: List[int] = dataclasses.field(default_factory=lambda: [2021, 2022])
    mask_train_years: List[int] = dataclasses.field(default_factory=lambda: list(range(2000, 2018)))
    mask_val_years: List[int] = dataclasses.field(default_factory=lambda: [2018])
    data_freq: int = 6
    list_eval_intervals: List[int] = dataclasses.field(default_factory=lambda: [6, 12, 24])
    model_variables: List[str] = dataclasses.field(default_factory=lambda: list(MODEL_VARIABLES))
    anen_variables: List[str] = dataclasses.field(default_factory=lambda: list(ANEN_VARIABLES))
    eval_variables: List[str] = dataclasses.field(default_factory=lambda: list(EVAL_VARIABLES))
    lead_times: Dict[str, int] = dataclasses.field(default_factory=lambda: dict(LEAD_TIME_LABELS))
    embedding_mode: str = "slow_path"  # slow_path | y2
    anen_pool_factor: int = 4
    top_k: int = 50
    top_k_list: List[int] = dataclasses.field(default_factory=lambda: [20, 50, 100])
    batch_size: int = 8
    use_month_filter: bool = True
    time_decay_halflife_years: float = 15.0
    pca_dim: int = 0  # 0 = no PCA
    ic_filter: str = "monthly_first"  # monthly_first | daily
    max_train_ics: Optional[int] = None
    max_test_ics: Optional[int] = None
    hidden_size: int = 384
    depth: int = 12
    num_heads: int = 6
    patch_size: int = 2
    step_ratio: float = 0.5
    hybrid_crossover_days: float = 9.4  # AR→analog linear crossover for hybrid_ar_latent
    # Tail / storyline ensembles (latent_cosine search + alternate aggregation)
    extremeness_tau_k: float = 2.0  # EU T2m warm-anomaly scale for exp reweighting (K)
    quantile_level: float = 0.85  # per-gridpoint quantile over top-k analog futures
    eu_lat_min: float = 35.0
    eu_lat_max: float = 70.0
    eu_lon_min: float = -10.0
    eu_lon_max: float = 40.0
    # 2-stage retrieve → rerank (EU Z500 IC pattern)
    retrieve_wide_k: int = 200
    rerank_final_k: int = 0  # if >0, override top_k for rerank methods
    rerank_blend: float = 0.5  # blend latent score vs EU pattern corr
    rerank_variable: str = "geopotential_500"
    # Contrastive retrieval projector (optional; index built with projected embs)
    projector_path: Optional[str] = None
    contrastive_lead_hours: int = 720
    contrastive_temperature: float = 0.1

    @property
    def hybrid_crossover_hours(self) -> float:
        return self.hybrid_crossover_days * 24.0

    @property
    def max_lead_hours(self) -> int:
        return max(self.lead_times.values())

    @property
    def max_lead_steps(self) -> int:
        return self.max_lead_hours // self.data_freq


def load_config(path: str | Path) -> AnalogLRFConfig:
    with open(path) as f:
        raw: Dict[str, Any] = yaml.safe_load(f)
    fields = {f.name for f in dataclasses.fields(AnalogLRFConfig)}
    kwargs = {k: v for k, v in raw.items() if k in fields}
    return AnalogLRFConfig(**kwargs)
