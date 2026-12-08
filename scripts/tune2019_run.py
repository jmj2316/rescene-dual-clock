#!/usr/bin/env python3
"""Seeded launcher for ensemble_generative_poc.py, used to tune the inference-time
constants (mid_damp / var_scale) on the LAST TRAIN YEAR (2019) instead of the test year.

_doy_clim_norm() shuffles the donor years with the *global* `random` module, so the
nudge target (a 4-year mean) differs run to run. Seeding it makes configs comparable.
All arguments are forwarded unchanged to ensemble_generative_poc.py.
"""
import random
import runpy
import sys
from pathlib import Path

random.seed(0)
sys.argv = ["ensemble_generative_poc.py"] + sys.argv[1:]
runpy.run_path(str(Path(__file__).with_name("ensemble_generative_poc.py")), run_name="__main__")
