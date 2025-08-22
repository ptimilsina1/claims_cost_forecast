import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error

def evaluate_model(name, y_true, y_pred):
    """Evaluate model performance"""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = mean_absolute_percentage_error(y_true, y_pred) * 100
    print(f"{name} Performance:")
    print(f"MAE: {mae:.2f}, RMSE: {rmse:.2f}, MAPE: {mape:.2f}%\n")
    return mae, rmse, mape

def plot_forecasts(test, forecasts, model_names):
    """Plot actual vs forecasted values"""
    plt.figure(figsize=(12, 6))
    plt.plot(test.index, test.values, label='Actual', color='black', linewidth=2)
    
    colors = ['blue', 'red', 'green', 'purple', 'orange', 'brown']
    for i, (forecast, name) in enumerate(zip(forecasts, model_names)):
        plt.plot(test.index, forecast, label=name, color=colors[i], linestyle='--')
    
    plt.title('Medical Claims Cost Forecasting')
    plt.xlabel('Date')
    plt.ylabel('Cost')
    plt.legend()
    plt.grid(True)
    plt.savefig('forecast_comparison.png')
    plt.show()

def compare_models(results):
    """Compare model performance in a table"""
    df = pd.DataFrame(results, columns=['Model', 'MAE', 'RMSE', 'MAPE'])
    df = df.sort_values('MAE')
    print("\nModel Comparison:")
    print(df.to_string(index=False))
    return df