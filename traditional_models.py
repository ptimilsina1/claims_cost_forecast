import pandas as pd
import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from prophet import Prophet
from itertools import product
from sklearn.metrics import mean_absolute_error

def tune_sarima(train, test):
    """Hyperparameter tuning for SARIMA"""
    p = d = q = range(0, 3)
    P = D = Q = range(0, 2)
    s = 12
    param_grid = list(product(p, d, q, P, D, Q))
    
    best_model = None
    best_mae = float('inf')
    
    for params in param_grid:
        try:
            model = SARIMAX(train, order=(params[0], params[1], params[2]),
                          seasonal_order=(params[3], params[4], params[5], s))
            results = model.fit(disp=False)
            forecast = results.forecast(len(test))
            mae = mean_absolute_error(test, forecast)
            if mae < best_mae:
                best_mae = mae
                best_model = results
        except:
            continue
    
    return best_model

def tune_ets(train, test):
    """Hyperparameter tuning for ETS"""
    trend_params = ['add', 'mul', None]
    seasonal_params = ['add', 'mul', None]
    damped_params = [True, False]
    
    best_model = None
    best_mae = float('inf')
    
    for trend in trend_params:
        for seasonal in seasonal_params:
            for damped in damped_params:
                try:
                    model = ExponentialSmoothing(train, trend=trend, seasonal=seasonal,
                                               seasonal_periods=12, damped_trend=damped)
                    results = model.fit()
                    forecast = results.forecast(len(test))
                    mae = mean_absolute_error(test, forecast)
                    if mae < best_mae:
                        best_mae = mae
                        best_model = results
                except:
                    continue
    
    return best_model

def tune_prophet(train, test):
    """Hyperparameter tuning for Prophet"""
    prophet_train = train.reset_index().rename(columns={'Date': 'ds', 'Cost': 'y'})
    
    param_grid = {
        'changepoint_prior_scale': [0.01, 0.1, 0.5],
        'seasonality_prior_scale': [0.01, 0.1, 1.0],
        'seasonality_mode': ['additive', 'multiplicative']
    }
    
    best_model = None
    best_mae = float('inf')
    
    for cps in param_grid['changepoint_prior_scale']:
        for sps in param_grid['seasonality_prior_scale']:
            for smode in param_grid['seasonality_mode']:
                model = Prophet(
                    changepoint_prior_scale=cps,
                    seasonality_prior_scale=sps,
                    seasonality_mode=smode,
                    yearly_seasonality=True
                )
                model.fit(prophet_train)
                future = model.make_future_dataframe(periods=len(test), freq='M')
                forecast = model.predict(future)['yhat'].iloc[-len(test):]
                mae = mean_absolute_error(test, forecast)
                if mae < best_mae:
                    best_mae = mae
                    best_model = model
    
    return best_model