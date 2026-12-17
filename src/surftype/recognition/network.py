"""Small CPU Conv1D/GRU model. Torch is imported only for an explicit learned run."""

from __future__ import annotations

from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from .temporal import TapWindow


def _torch():
    try:
        import torch
    except ImportError as exc:
        raise ValueError("temporal detection requires uv run --extra train surftype ...") from exc
    return torch


def _network(torch):
    nn = torch.nn

    class TapNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv1d(5, 16, kernel_size=3, padding=1)
            self.gru = nn.GRU(16, 12, batch_first=True)
            self.output = nn.Linear(12, 1)

        def forward(self, x):
            local = torch.relu(self.conv(x))
            _, state = self.gru(local.transpose(1, 2))
            return self.output(state[-1]).squeeze(-1)

    return TapNet()


def fit_tap_model(x: np.ndarray, y: np.ndarray, path: Path, epochs: int) -> None:
    """Fit training windows only. Save plain numeric arrays and no training samples."""
    torch = _torch()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        net = _network(torch)
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.004)
        inputs = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
        targets = torch.as_tensor(y, dtype=torch.float32)
        positives = int(targets.sum())
        if not 0 < positives < len(targets):
            raise ValueError("training requires both taps and non-taps")
        weight = min(15.0, (len(y) - positives) / positives)
        loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight))
        for _ in range(epochs):
            for indices in torch.randperm(len(y)).split(256):
                optimizer.zero_grad()
                loss = loss_fn(net(inputs[indices]), targets[indices])
                if not torch.isfinite(loss):
                    raise ValueError("non-finite temporal training loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                optimizer.step()
        weights = {key: value.detach().numpy() for key, value in net.state_dict().items()}
        with path.open("xb") as stream:
            np.savez(stream, version=1, **weights)


def load_scorer(path: str):
    if not path:
        raise ValueError("recognition.learned_model_path is required when detector is learned")
    torch = _torch()
    net = _network(torch)
    try:
        with np.load(Path(path).expanduser(), allow_pickle=False) as archive:
            expected = net.state_dict()
            if set(archive.files) != set(expected) | {"version"} or archive["version"].item() != 1:
                raise ValueError("unsupported temporal model")
            weights = {}
            for name, param in expected.items():
                value = archive[name]
                if (
                    value.shape != tuple(param.shape)
                    or value.dtype != np.float32
                    or not np.isfinite(value).all()
                ):
                    raise ValueError("invalid temporal model parameters")
                weights[name] = torch.from_numpy(value)
            net.load_state_dict(weights)
    except (BadZipFile, TypeError, EOFError) as exc:
        raise ValueError("invalid temporal model file") from exc
    net.eval()

    @torch.inference_mode()
    def score(w: TapWindow) -> np.ndarray:
        return torch.sigmoid(net(torch.from_numpy(w.values))).numpy()

    return score
