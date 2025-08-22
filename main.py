import numpy as np
import pandas as pd
from data_preprocessing import load_and_preprocess, split_data, scale_data, create_sequences
from traditional_models import tune_sarima, tune_ets, tune_prophet
from neural_networks import tune_neural_network
from evaluation import evaluate_model, plot_forecasts, compare_models

def main():
    # Load and preprocess data
    data = load_and_preprocess('medical_claims.csv')
    train, test = split_data(data)
    
    # Traditional Models
    print("Tuning SARIMA...")
    sarima_model = tune_sarima(train, test)
    sarima_forecast = sarima_model.forecast(len(test))
    
    print("Tuning ETS...")
    ets_model = tune_ets(train, test)
    ets_forecast = ets_model.forecast(len(test))
    
    print("Tuning Prophet...")
    prophet_model = tune_prophet(train, test)
    future = prophet_model.make_future_dataframe(periods=len(test), freq='M')
    prophet_forecast = prophet_model.predict(future)['yhat'].iloc[-len(test):]
    
    # Neural Networks
    scaler, train_scaled, test_scaled = scale_data(train, test)
    n_steps = 12
    X_train, y_train = create_sequences(train_scaled, n_steps)
    X_test, y_test = create_sequences(test_scaled, n_steps)
    
    X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
    X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))
    
    print("Tuning LSTM...")
    lstm_model, lstm_params = tune_neural_network('lstm', X_train, y_train, X_test, y_test, scaler)
    lstm_forecast = lstm_model.predict(X_test)
    lstm_forecast = scaler.inverse_transform(lstm_forecast)
    
    print("Tuning GRU...")
    gru_model, gru_params = tune_neural_network('gru', X_train, y_train, X_test, y_test, scaler)
    gru_forecast = gru_model.predict(X_test)
    gru_forecast = scaler.inverse_transform(gru_forecast)
    
    print("Tuning LSTM-GRU...")
    hybrid_model, hybrid_params = tune_neural_network('lstm_gru', X_train, y_train, X_test, y_test, scaler)
    hybrid_forecast = hybrid_model.predict(X_test)
    hybrid_forecast = scaler.inverse_transform(hybrid_forecast)
    
    # Evaluate all models
    results = []
    forecasts = [sarima_forecast, ets_forecast, prophet_forecast, 
                 lstm_forecast, gru_forecast, hybrid_forecast]
    model_names = ['SARIMA', 'ETS', 'Prophet', 'LSTM', 'GRU', 'LSTM-GRU']
    
    for name, forecast in zip(model_names, forecasts):
        mae, rmse, mape = evaluate_model(name, test, forecast)
        results.append([name, mae, rmse, mape])
    
    # Compare models
    compare_models(results)
    
    # Plot forecasts
    plot_forecasts(test, forecasts, model_names)
    
    # Save best model
    best_model_name = min(results, key=lambda x: x[1])[0]
    print(f"\nBest model: {best_model_name}")
    
    if best_model_name == 'LSTM-GRU':
        hybrid_model.save('best_model.h5')
        print("Best model saved as 'best_model.h5'")

if __name__ == "__main__":
    main()