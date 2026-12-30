import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf

ROOT = Path(__file__).resolve().parent


def make_windows(series: np.ndarray, lookback: int):
    X, y = [], []
    for i in range(lookback, len(series)):
        X.append(series[i - lookback:i])
        y.append(series[i])
    return np.array(X)[..., None], np.array(y)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--lookback', type=int, default=30)
    parser.add_argument('--units', type=int, default=64)
    parser.add_argument('--csv', type=Path, default=ROOT / 'data' / 'stock_close.csv')
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(42)
    out = ROOT / 'outputs'; out.mkdir(exist_ok=True)
    models = ROOT / 'models'; models.mkdir(exist_ok=True)

    df = pd.read_csv(args.csv)
    prices = df['Close'].to_numpy(dtype=np.float32)
    n = len(prices)
    train_end, val_end = int(0.70 * n), int(0.85 * n)

    scaler = MinMaxScaler()
    scaler.fit(prices[:train_end].reshape(-1, 1))
    scaled = scaler.transform(prices.reshape(-1, 1)).ravel()

    X_all, y_all = make_windows(scaled, args.lookback)
    idx = np.arange(len(y_all)) + args.lookback
    X_train, y_train = X_all[idx < train_end], y_all[idx < train_end]
    X_val, y_val = X_all[(idx >= train_end) & (idx < val_end)], y_all[(idx >= train_end) & (idx < val_end)]
    X_test, y_test = X_all[idx >= val_end], y_all[idx >= val_end]

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(args.lookback, 1)),
        tf.keras.layers.SimpleRNN(args.units, return_sequences=True),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.SimpleRNN(args.units // 2),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(1)
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss='mse', metrics=['mae'])

    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(str(models / 'rnn_stock.keras'), save_best_only=True)
    ]
    hist = model.fit(X_train, y_train, validation_data=(X_val, y_val),
                     epochs=args.epochs, batch_size=32, callbacks=callbacks, verbose=1)

    for metric, fname in [('loss', 'loss_curve.png'), ('mae', 'mae_curve.png')]:
        plt.figure()
        plt.plot(hist.history[metric], label='Training')
        plt.plot(hist.history['val_' + metric], label='Validation')
        plt.xlabel('Epoch (zero-based)'); plt.ylabel(metric.upper())
        plt.legend(); plt.tight_layout(); plt.savefig(out / fname, dpi=180); plt.close()

    pred_scaled = model.predict(X_test, verbose=0).ravel()
    pred_price = scaler.inverse_transform(pred_scaled.reshape(-1, 1)).ravel()
    actual_price = scaler.inverse_transform(y_test.reshape(-1, 1)).ravel()
    rmse = float(np.sqrt(np.mean((actual_price - pred_price) ** 2)))
    mae = float(np.mean(np.abs(actual_price - pred_price)))
    print(f'Test RMSE: {rmse:.2f} USD | Test MAE: {mae:.2f} USD')


if __name__ == '__main__':
    main()
