import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

def load_and_preprocess(filepath):
    """Load and preprocess medical claims data"""
    data = pd.read_csv(filepath, parse_dates=['Date'], index_col='Date')
    data = data.resample('M').sum()  # Monthly aggregation
    return data

def split_data(data, test_size=0.2):
    """Split data into train and test sets"""
    split_idx = int(len(data) * (1 - test_size))
    train, test = data.iloc[:split_idx], data.iloc[split_idx:]
    return train, test

def scale_data(train, test):
    """Scale data for neural networks"""
    scaler = MinMaxScaler()
    train_scaled = scaler.fit_transform(train)
    test_scaled = scaler.transform(test)
    return scaler, train_scaled, test_scaled

def create_sequences(data, n_steps):
    """Create sequences for neural networks"""
    X, y = [], []
    for i in range(len(data) - n_steps):
        X.append(data[i:i+n_steps])
        y.append(data[i+n_steps])
    return np.array(X), np.array(y)