import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--horizon', type=int, default=5)
    parser.add_argument('--lookback', type=int, default=30)
    parser.add_argument('--csv', type=Path, default=ROOT / 'data' / 'stock_close.csv')
    args = parser.parse_args()

    model = tf.keras.models.load_model(ROOT / 'models' / 'rnn_stock.keras')
    prices = pd.read_csv(args.csv)['Close'].to_numpy(dtype=np.float32)
    scaler = MinMaxScaler()
    scaler.fit(prices[:int(0.70 * len(prices))].reshape(-1, 1))
    window = scaler.transform(prices[-args.lookback:].reshape(-1, 1)).ravel().tolist()

    forecasts = []
    for _ in range(args.horizon):
        x = np.array(window[-args.lookback:], dtype=np.float32).reshape(1, args.lookback, 1)
        next_scaled = float(model.predict(x, verbose=0)[0, 0])
        window.append(next_scaled); forecasts.append(next_scaled)

    forecast_prices = scaler.inverse_transform(np.array(forecasts).reshape(-1, 1)).ravel()
    for step, val in enumerate(forecast_prices, start=1):
        print(f'Day +{step} Forecast Close: ${val:.2f}')


if __name__ == '__main__':
    main()
