# Medical Claims Cost Forecasting

## Project Overview
This project implements time series forecasting for medical claims cost using various methods:
- Traditional Models: SARIMA, ETS, Prophet
- Neural Networks: LSTM, GRU, LSTM-GRU Hybrid

## Features
- Comprehensive hyperparameter tuning for all models
- Model evaluation using MAE, RMSE, and MAPE metrics
- Visualization of forecast results
- Automated model selection and saving

## File Structure
```
├── data_preprocessing.py    # Data loading and preprocessing
├── traditional_models.py    # SARIMA, ETS, Prophet models
├── neural_networks.py       # LSTM, GRU, LSTM-GRU models
├── evaluation.py            # Model evaluation and visualization
├── main.py                  # Main execution script
├── requirements.txt         # Python dependencies
└── README.md                # Project documentation
```

## Setup Instructions
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Prepare your data:
   - Place your medical claims data in `medical_claims.csv`
   - CSV should have columns: `Date` (YYYY-MM-DD) and `Cost` (numeric)

3. Run the project:
   ```bash
   python main.py
   ```

## Output
- Model performance metrics in console
- Forecast comparison plot (`forecast_comparison.png`)
- Best model saved as `best_model.h5`

## Hyperparameter Tuning
Each model uses grid search with the following parameters:

### Traditional Models
- **SARIMA**: (p,d,q)(P,D,Q,s) combinations
- **ETS**: Trend, seasonal, and damping parameters
- **Prophet**: Changepoint and seasonality parameters

### Neural Networks
- **Units**: [30, 50, 70]
- **Learning Rate**: [0.001, 0.01]
- **Dropout**: [0.1, 0.2]
- **Batch Size**: [16, 32]

## Model Comparison
The project automatically compares all models and selects the best performer based on MAE.

## Future Enhancements
- Incorporate external regressors (holidays, policy changes)
- Implement ensemble methods
- Add attention mechanisms to neural networks
- Include additional evaluation metrics (MASE, RMSSE)
```

This complete project structure provides:
1. Modular code organization
2. Comprehensive hyperparameter tuning
3. Model evaluation and comparison
4. Visualization capabilities
5. Best model selection and saving
6. Clear documentation and setup instructions

To use the project:
1. Place your `medical_claims.csv` file in the project directory
2. Install dependencies from `requirements.txt`
3. Run `python main.py`
4. View results in console and generated plot
5. Use the saved best model for future predictions