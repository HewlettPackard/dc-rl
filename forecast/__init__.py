"""Forecasters for the geo planners, built from past data only (no true future):
    series.py     the CI / weather series exactly as the simulator plays them (cached)
    quantile.py   direct multi-horizon linear quantile regression, its recursive (iterated one-step) use, and an
                  online conformal margin
    weather.py    same time on the previous day
    workload.py   fleet-level arriving work per slack class (direct quantile model)
    eval_ci.py, eval_weather.py, eval_workload.py   fit / evaluate (train 2022, choose on 2021, report on 2023)
"""
