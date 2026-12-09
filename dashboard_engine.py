
"""
Simulation engine for the Indonesian ABM dashboard.

This module connects dashboard.py to abm_indonesia.py.
Monte Carlo simulations run sequentially for Windows compatibility.
"""

import copy
import pandas as pd

import abm_indonesia as A


# Keep an untouched copy of the original Indonesian parameters.
BASE_PARAM = copy.deepcopy(A.PARAM)


def make_shock(cfg=None):
    """
    Create an Indonesian economic shock.

    Supported configuration:
    - on: activate/deactivate the shock
    - duration: number of quarters affected
    - consumption_drop: percentage reduction in consumption (0 to 1)
    - export_drop: percentage reduction in exports (0 to 1)
    """

    if not cfg or not cfg.get("on", False):
        return None

    duration = int(cfg.get("duration", 1))
    consumption_drop = float(cfg.get("consumption_drop", 0.0))
    export_drop = float(cfg.get("export_drop", 0.0))

    consumption = {
        t: 1.0 - consumption_drop
        for t in range(1, duration + 1)
    }

    exports = {
        t: 1.0 - export_drop
        for t in range(1, duration + 1)
    }

    return A.Shock(
        consumption=consumption,
        exports=exports
    )


def _set_parameters(param_over=None):
    """
    Reset parameters to their original values,
    then apply any dashboard overrides.
    """

    A.PARAM.clear()
    A.PARAM.update(copy.deepcopy(BASE_PARAM))

    if param_over:
        A.PARAM.update(copy.deepcopy(param_over))


def run(
    param_over=None,
    origin=None,
    horizon=8,
    n_mc=50,
    seed=0,
    shock_cfg=None
):
    """
    Run Indonesian ABM Monte Carlo simulations.

    Returns a DataFrame containing all simulation paths.
    """

    original_params = copy.deepcopy(A.PARAM)

    try:
        _set_parameters(param_over)

        # Load Indonesian historical data.
        df = A.load_data()

        # Restrict historical data to the selected starting quarter.
        if origin is not None:
            origin = pd.Timestamp(origin)
            df_hist = df.loc[:origin].copy()
        else:
            df_hist = df.copy()

        if df_hist.empty:
            raise ValueError(
                "No historical data is available before the selected origin."
            )

        # Convert dashboard settings into the model's Shock object.
        shock = make_shock(shock_cfg)

        # Run Monte Carlo simulations sequentially.
        results = A.simulate(
            df_hist=df_hist,
            horizon=int(horizon),
            n_mc=int(n_mc),
            seed0=int(seed),
            shock=shock
        )

        return results

    finally:
        # Restore the original parameters after simulation.
        A.PARAM.clear()
        A.PARAM.update(original_params)


def calibration(param_over=None, origin=None):
    """
    Create one Indonesian ABM instance for displaying
    calibrated model characteristics in the dashboard.
    """

    original_params = copy.deepcopy(A.PARAM)

    try:
        _set_parameters(param_over)

        df = A.load_data()

        if origin is not None:
            origin = pd.Timestamp(origin)
            df_hist = df.loc[:origin].copy()
        else:
            df_hist = df.copy()

        if df_hist.empty:
            raise ValueError(
                "No historical data is available before the selected origin."
            )

        model = A.ABM(df_hist, seed=0)

        return model

    finally:
        A.PARAM.clear()
        A.PARAM.update(original_params)
