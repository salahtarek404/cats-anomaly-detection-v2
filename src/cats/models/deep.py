"""PyTorch autoencoders: dense (point or window), LSTM and 1D-CNN.

All train on nominal data only and score by reconstruction error. Training
windows are gathered on the fly from one contiguous tensor, so 900k rows x
256-step windows never have to be materialised.
"""
from __future__ import annotations

import copy
import time

import numpy as np

from .base import Detector

try:
    import torch
    from torch import nn
except ImportError:  # the classical models and the metrics work without torch
    torch = None
    nn = None


def _require_torch():
    if torch is None:
        raise ImportError("PyTorch is required for the deep models: pip install torch")


# ------------------------------------------------------------------ networks
if nn is not None:

    class MLPAE(nn.Module):
        def __init__(self, d_in: int, hidden=(64, 32, 16), out_activation: str = "linear",
                     batchnorm: bool = False):
            super().__init__()
            layers, prev = [], d_in
            dims = list(hidden) + list(reversed(hidden[:-1]))
            for h in dims:
                layers.append(nn.Linear(prev, h))
                if batchnorm:
                    layers.append(nn.BatchNorm1d(h))
                layers.append(nn.ReLU())
                prev = h
            layers.append(nn.Linear(prev, d_in))
            if out_activation == "tanh":
                layers.append(nn.Tanh())
            self.net = nn.Sequential(*layers)
            for m in self.modules():                 # Keras defaults: glorot_uniform, zero bias
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    nn.init.zeros_(m.bias)

        def forward(self, x):
            return self.net(x.reshape(x.shape[0], -1)).reshape(x.shape)

    class LSTMAE(nn.Module):
        def __init__(self, n_channels: int, hidden: int = 64, latent: int = 32, num_layers: int = 1):
            super().__init__()
            self.enc = nn.LSTM(n_channels, hidden, num_layers, batch_first=True)
            self.to_latent = nn.Linear(hidden, latent)
            self.from_latent = nn.Linear(latent, hidden)
            self.dec = nn.LSTM(hidden, hidden, num_layers, batch_first=True)
            self.out = nn.Linear(hidden, n_channels)

        def forward(self, x):
            _, (h, _) = self.enc(x)
            z = self.to_latent(h[-1])
            d = self.from_latent(z).unsqueeze(1).expand(-1, x.shape[1], -1).contiguous()
            y, _ = self.dec(d)
            return self.out(y)

    class ConvAE(nn.Module):
        """1D-CNN autoencoder: two stride-2 conv blocks down, two transposed convs up."""

        def __init__(self, n_channels: int, channels=(32, 64), latent: int = 16, kernel: int = 5):
            super().__init__()
            c1, c2 = channels
            p = kernel // 2
            self.enc = nn.Sequential(
                nn.Conv1d(n_channels, c1, kernel, stride=2, padding=p), nn.ReLU(),
                nn.Conv1d(c1, c2, kernel, stride=2, padding=p), nn.ReLU(),
                nn.Conv1d(c2, latent, 1),
            )
            self.dec = nn.Sequential(
                nn.ConvTranspose1d(latent, c2, 4, stride=2, padding=1), nn.ReLU(),
                nn.ConvTranspose1d(c2, c1, 4, stride=2, padding=1), nn.ReLU(),
                nn.Conv1d(c1, n_channels, 1),
            )

        def forward(self, x):
            z = self.enc(x.transpose(1, 2))
            return self.dec(z).transpose(1, 2)


# ----------------------------------------------------------------- detectors
class TorchDetector(Detector):
    name = "torch_ae"

    def __init__(self, window: int = 1, optimizer: str = "adam", lr: float = 1e-3, epochs: int = 20,
                 batch_size: int = 256, windows_per_epoch: int | None = 200_000, train_stride: int = 1,
                 patience: int | None = 5, val_windows: int = 50_000, seed: int = 0,
                 device: str | None = None, keras_compat: bool = False, shuffle: bool = True, **kw):
        _require_torch()
        super().__init__(window=window, **kw)
        self.optimizer, self.lr, self.epochs, self.batch_size = optimizer, lr, epochs, batch_size
        self.windows_per_epoch, self.train_stride, self.patience = windows_per_epoch, train_stride, patience
        self.val_windows, self.seed, self.keras_compat, self.shuffle = val_windows, seed, keras_compat, shuffle
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.history: list[dict] = []

    def build(self, n_channels: int):
        raise NotImplementedError

    def _opt(self, params):
        eps = 1e-7 if self.keras_compat else 1e-8
        if self.optimizer == "rmsprop":   # Keras RMSprop default rho=0.9 (torch alpha=0.99)
            return torch.optim.RMSprop(params, lr=self.lr, alpha=0.9 if self.keras_compat else 0.99, eps=eps)
        if self.optimizer == "adam":
            return torch.optim.Adam(params, lr=self.lr, eps=eps)
        raise ValueError(self.optimizer)

    def _gather(self, X_t, starts):
        idx = torch.as_tensor(starts, device=self.device)
        return X_t[idx[:, None] + self._ar]

    @torch.no_grad() if torch is not None else (lambda f: f)
    def _val_loss(self, X_v, starts):
        self.net.eval()
        tot, cnt = 0.0, 0
        for i in range(0, len(starts), 4096):
            xb = self._gather(X_v, starts[i:i + 4096])
            tot += float(((self.net(xb) - xb) ** 2).sum()); cnt += xb.numel()
        self.net.train()
        return tot / max(cnt, 1)

    def fit(self, X_train, X_val=None):
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        n, C = X_train.shape
        self.n_channels = C
        self.net = self.build(C).to(self.device)
        self._ar = torch.arange(self.window, device=self.device)
        X_t = torch.from_numpy(np.ascontiguousarray(X_train, dtype=np.float32)).to(self.device)
        starts = np.arange(0, n - self.window + 1, self.train_stride)
        if X_val is not None and len(X_val) >= self.window:
            X_v = torch.from_numpy(np.ascontiguousarray(X_val, dtype=np.float32)).to(self.device)
            vs = np.arange(0, len(X_val) - self.window + 1)
            v_starts = vs[np.linspace(0, len(vs) - 1, min(self.val_windows, len(vs))).astype(int)]
        else:
            X_v = None
        opt = self._opt(self.net.parameters())
        best, best_state, bad = float("inf"), None, 0
        self.net.train()
        for ep in range(self.epochs):
            t0 = time.time()
            order = rng.permutation(starts) if self.shuffle else starts
            if self.windows_per_epoch:
                order = order[: self.windows_per_epoch]
            tot = 0.0
            for i in range(0, len(order), self.batch_size):
                xb = self._gather(X_t, order[i:i + self.batch_size])
                loss = ((self.net(xb) - xb) ** 2).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                tot += float(loss) * len(xb)
            rec = {"epoch": ep + 1, "train_loss": tot / len(order), "seconds": time.time() - t0}
            if X_v is not None:
                rec["val_loss"] = self._val_loss(X_v, v_starts)
                if rec["val_loss"] < best - 1e-7:
                    best, bad = rec["val_loss"], 0
                    best_state = copy.deepcopy({k: v.detach().cpu() for k, v in self.net.state_dict().items()})
                else:
                    bad += 1
            self.history.append(rec)
            print(f"  [{self.name}] epoch {ep + 1}/{self.epochs} " +
                  " ".join(f"{k}={v:.5f}" for k, v in rec.items() if k.endswith("loss")), flush=True)
            if self.patience and X_v is not None and bad >= self.patience:
                break
        if self.patience and best_state is not None:
            self.net.load_state_dict(best_state)
        self.net.eval()
        return self

    def window_errors(self, W):
        with torch.no_grad():
            xb = torch.from_numpy(np.ascontiguousarray(W, dtype=np.float32)).to(self.device)
            return ((self.net(xb) - xb) ** 2).cpu().numpy()

    def to_cpu(self):
        self.device = "cpu"
        self.net = self.net.cpu().eval()
        self._ar = self._ar.cpu()
        return self

    def describe(self):
        d = super().describe()
        d.update(optimizer=self.optimizer, lr=self.lr, epochs=self.epochs, batch_size=self.batch_size,
                 windows_per_epoch=self.windows_per_epoch, epochs_run=len(self.history),
                 n_params=sum(p.numel() for p in self.net.parameters()) if hasattr(self, "net") else None)
        return d


class DenseAEDetector(TorchDetector):
    """Dense autoencoder. window=1 + hidden=(64,32,16) + tanh output + rmsprop
    + keras_compat reproduces the original 'Model 2'."""
    name = "dense_ae"

    def __init__(self, hidden=(64, 32, 16), out_activation: str = "linear", batchnorm: bool = False, **kw):
        super().__init__(**kw)
        self.hidden, self.out_activation, self.batchnorm = tuple(hidden), out_activation, batchnorm

    def build(self, C):
        return MLPAE(self.window * C, self.hidden, self.out_activation, self.batchnorm)

    def describe(self):
        d = super().describe()
        d.update(hidden=list(self.hidden), out_activation=self.out_activation)
        return d


class LSTMAEDetector(TorchDetector):
    name = "lstm_ae"

    def __init__(self, hidden: int = 64, latent: int = 32, num_layers: int = 1, **kw):
        super().__init__(**kw)
        self.hidden, self.latent, self.num_layers = hidden, latent, num_layers

    def build(self, C):
        return LSTMAE(C, self.hidden, self.latent, self.num_layers)

    def describe(self):
        d = super().describe()
        d.update(hidden=self.hidden, latent=self.latent, num_layers=self.num_layers)
        return d


class ConvAEDetector(TorchDetector):
    name = "cnn_ae"

    def __init__(self, channels=(32, 64), latent: int = 16, kernel: int = 5, **kw):
        super().__init__(**kw)
        if self.window % 4:
            raise ValueError("cnn_ae needs a window divisible by 4")
        self.channels, self.latent, self.kernel = tuple(channels), latent, kernel

    def build(self, C):
        return ConvAE(C, self.channels, self.latent, self.kernel)

    def describe(self):
        d = super().describe()
        d.update(channels=list(self.channels), latent=self.latent, kernel=self.kernel)
        return d
