# RNN Time-Series & Stock Forecasting

Program and Output Report repository for **Neural Networks and Deep Learning (Course Code: 22CS73)**, VII Semester, Academic Year 2026–2027.

**Institution:** Department of Computer Science & Engineering, Faculty of Engineering & Technology, Sharnbasva University, Kalaburagi, Karnataka  
**Guidance:** Mrs. Shilpa Patil, Assistant Professor

## Team Members

| Name | USN |
| :--- | :--- |
| DEVIKA | SG23CSE050 |
| CHINMAYA | SG23CSE046 |
| MOHD ZAYED AFHAM | SG24CSE501 |

## Overview

- **Model Architecture:** Stacked Recurrent Neural Network (`SimpleRNN`) with two recurrent layers (64 and 32 units), dropout regularization (0.2), and a Dense linear output layer trained with Adam (`1e-3`) and MSE loss.
- **Dataset Split:** Historical daily stock market time-series (1,500 trading days) split chronologically into 70% training (1,050 days), 15% validation (225 days), and 15% testing (225 days), using a sliding lookback window of 30 days.
- **Environment:** Python 3.11+, TensorFlow/Keras, NumPy, Pandas, Matplotlib, scikit-learn, and yfinance.

## Project Files

- `train_rnn.py` — Preprocesses closing prices, builds sliding windows, trains the stacked SimpleRNN model with early stopping and checkpointing, saves learning curves, and evaluates test RMSE and MAE.
- `predict_rnn.py` — Loads the trained model (`models/rnn_stock.keras`) and forecasts closing prices over a configurable horizon.
- `requirements.txt` — Python package dependencies.
- `data/stock_close.csv` — Sample synthetic 1,500-trading-day stock dataset formatted for running the scripts (`Date`, `Open`, `High`, `Low`, `Close`, `Volume`).
- `RNN_TimeSeries_Stock_Forecasting_Report.pdf` — Submitted activity report with figures and results.

## Execution Commands

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. The included `data/stock_close.csv` is a sample synthetic dataset formatted so the scripts run out of the box. You can replace it with your own stock CSV (containing a `Close` column) or pass `--csv path/to/file.csv`.
3. Train and evaluate the model:
   ```bash
   python train_rnn.py --epochs 12 --lookback 30 --units 64
   ```
4. Forecast future closing prices:
   ```bash
   python predict_rnn.py --horizon 5
   ```

## Reported Results

- **Best Checkpoint:** Epoch 9 (Val MSE: 0.0113, Val MAE: 0.0700)
- **Test RMSE:** $1.29
- **Test MAE:** $1.04
- **MAPE:** 0.57%
- **Directional Accuracy:** 77.23%
