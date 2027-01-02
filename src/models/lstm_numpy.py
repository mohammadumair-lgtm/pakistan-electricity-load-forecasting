"""Small LSTM implemented in NumPy (no deep-learning framework needed).

Author: Muhammad Umair Naveed

Deliberately small and dependency-free so the whole project reruns on a
laptop CPU: input window of past hourly load/weather, static target-day
features concatenated to the final hidden state, direct 24-hour output.
Trained with Adam, gradient clipping and early stopping on validation loss.
This is a fair, honest deep-learning comparison point — not a tuned
state-of-the-art network, and the report says so.
"""
from __future__ import annotations

import numpy as np


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


class LSTMForecaster:
    def __init__(self, n_features: int, n_static: int, horizon: int = 24,
                 hidden: int = 48, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.hidden, self.horizon = hidden, horizon
        scale = lambda *shape: rng.normal(0, np.sqrt(1.0 / shape[0]), shape)
        self.params = {
            "Wx": scale(n_features, 4 * hidden),
            "Wh": scale(hidden, 4 * hidden),
            "b": np.zeros(4 * hidden),
            "Wo": scale(hidden + n_static, horizon),
            "bo": np.zeros(horizon),
        }
        # Forget-gate bias starts open, standard practice.
        self.params["b"][hidden:2 * hidden] = 1.0
        self.history: list[dict] = []

    def _forward(self, X, S):
        p, h_dim = self.params, self.hidden
        batch, steps, _ = X.shape
        h = np.zeros((batch, h_dim))
        c = np.zeros((batch, h_dim))
        cache = []
        for t in range(steps):
            gates = X[:, t] @ p["Wx"] + h @ p["Wh"] + p["b"]
            i = _sigmoid(gates[:, :h_dim])
            f = _sigmoid(gates[:, h_dim:2 * h_dim])
            g = np.tanh(gates[:, 2 * h_dim:3 * h_dim])
            o = _sigmoid(gates[:, 3 * h_dim:])
            c_new = f * c + i * g
            tanh_c = np.tanh(c_new)
            h_new = o * tanh_c
            cache.append((X[:, t], h, c, i, f, g, o, tanh_c))
            h, c = h_new, c_new
        joined = np.hstack([h, S])
        out = joined @ p["Wo"] + p["bo"]
        return out, (cache, joined, h)

    def predict(self, X, S):
        return self._forward(X, S)[0]

    def _backward(self, dout, state):
        p, h_dim = self.params, self.hidden
        cache, joined, _ = state
        grads = {k: np.zeros_like(v) for k, v in p.items()}
        grads["Wo"] = joined.T @ dout
        grads["bo"] = dout.sum(axis=0)
        dh = (dout @ p["Wo"].T)[:, :h_dim]
        dc = np.zeros_like(dh)
        for t in reversed(range(len(cache))):
            x_t, h_prev, c_prev, i, f, g, o, tanh_c = cache[t]
            do = dh * tanh_c
            dc_total = dc + dh * o * (1 - tanh_c ** 2)
            df, di, dg = dc_total * c_prev, dc_total * g, dc_total * i
            dc = dc_total * f
            dgates = np.hstack([di * i * (1 - i), df * f * (1 - f),
                                dg * (1 - g ** 2), do * o * (1 - o)])
            grads["Wx"] += x_t.T @ dgates
            grads["Wh"] += h_prev.T @ dgates
            grads["b"] += dgates.sum(axis=0)
            dh = dgates @ p["Wh"].T
        return grads

    def fit(self, X, S, Y, X_val, S_val, Y_val, epochs: int = 60,
            batch: int = 64, lr: float = 0.003, patience: int = 10, seed: int = 42):
        rng = np.random.default_rng(seed)
        m = {k: np.zeros_like(v) for k, v in self.params.items()}
        v = {k: np.zeros_like(v) for k, v in self.params.items()}
        best_val, best_params, bad, step = np.inf, None, 0, 0
        for epoch in range(epochs):
            order = rng.permutation(len(X))
            for start in range(0, len(X), batch):
                idx = order[start:start + batch]
                pred, state = self._forward(X[idx], S[idx])
                dout = 2 * (pred - Y[idx]) / pred.size
                grads = self._backward(dout, state)
                norm = np.sqrt(sum((g ** 2).sum() for g in grads.values()))
                if norm > 5.0:
                    grads = {k: g * 5.0 / norm for k, g in grads.items()}
                step += 1
                for k in self.params:
                    m[k] = 0.9 * m[k] + 0.1 * grads[k]
                    v[k] = 0.999 * v[k] + 0.001 * grads[k] ** 2
                    m_hat = m[k] / (1 - 0.9 ** step)
                    v_hat = v[k] / (1 - 0.999 ** step)
                    self.params[k] -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
            train_loss = float(np.mean((self.predict(X, S) - Y) ** 2))
            val_loss = float(np.mean((self.predict(X_val, S_val) - Y_val) ** 2))
            self.history.append({"epoch": epoch + 1, "train_mse": train_loss,
                                 "val_mse": val_loss})
            if val_loss < best_val - 1e-6:
                best_val, bad = val_loss, 0
                best_params = {k: val.copy() for k, val in self.params.items()}
            else:
                bad += 1
                if bad >= patience:
                    break
        if best_params is not None:
            self.params = best_params
        return self
