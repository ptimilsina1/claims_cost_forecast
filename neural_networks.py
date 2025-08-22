import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, GRU, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import mean_absolute_error

def build_lstm(units, learning_rate, dropout):
    """Build LSTM model"""
    model = Sequential([
        LSTM(units, activation='relu', input_shape=(12, 1),
             dropout=dropout, recurrent_dropout=dropout),
        Dense(1)
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
                  loss='mse')
    return model

def build_gru(units, learning_rate, dropout):
    """Build GRU model"""
    model = Sequential([
        GRU(units, activation='relu', input_shape=(12, 1),
            dropout=dropout, recurrent_dropout=dropout),
        Dense(1)
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
                  loss='mse')
    return model

def build_lstm_gru(lstm_units, gru_units, learning_rate, dropout):
    """Build LSTM-GRU hybrid model"""
    model = Sequential([
        LSTM(lstm_units, activation='relu', input_shape=(12, 1),
             return_sequences=True),
        Dropout(dropout),
        GRU(gru_units, activation='relu'),
        Dropout(dropout),
        Dense(1)
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
                  loss='mse')
    return model

def tune_neural_network(model_type, X_train, y_train, X_test, y_test, scaler):
    """Hyperparameter tuning for neural networks"""
    param_grid = {
        'units': [30, 50, 70],
        'learning_rate': [0.001, 0.01],
        'dropout': [0.1, 0.2],
        'batch_size': [16, 32]
    }
    
    best_model = None
    best_mae = float('inf')
    best_params = None
    
    for units in param_grid['units']:
        for lr in param_grid['learning_rate']:
            for dropout in param_grid['dropout']:
                for batch_size in param_grid['batch_size']:
                    if model_type == 'lstm':
                        model = build_lstm(units, lr, dropout)
                    elif model_type == 'gru':
                        model = build_gru(units, lr, dropout)
                    elif model_type == 'lstm_gru':
                        model = build_lstm_gru(units, units, lr, dropout)
                    
                    early_stop = EarlyStopping(patience=5, restore_best_weights=True)
                    
                    model.fit(X_train, y_train, epochs=100, batch_size=batch_size,
                              validation_split=0.1, callbacks=[early_stop], verbose=0)
                    
                    # Forecast
                    forecast = model.predict(X_test)
                    forecast = scaler.inverse_transform(forecast)
                    y_true = scaler.inverse_transform(y_test)
                    
                    mae = mean_absolute_error(y_true, forecast)
                    if mae < best_mae:
                        best_mae = mae
                        best_model = model
                        best_params = (units, lr, dropout, batch_size)
    
    return best_model, best_params