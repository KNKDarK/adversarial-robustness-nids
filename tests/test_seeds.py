"""Two runs with the same seed must produce identical model predictions."""

import numpy as np
import torch
import torch.nn as nn

from src.models.architectures import DNNModel
from src.utils.seeding import set_seed, torch_generator


def _train_once(seed: int, X_train, y_train, X_probe) -> np.ndarray:
    set_seed(seed)
    model = DNNModel(input_dim=X_train.shape[1], num_classes=2)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=32,
        shuffle=True,
        generator=torch_generator(seed),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    model.train()
    for _ in range(2):
        for x_b, y_b in loader:
            optimizer.zero_grad()
            criterion(model(x_b), y_b).backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        return torch.argmax(model(torch.from_numpy(X_probe)), dim=1).numpy()


def _data():
    rng = np.random.default_rng(11)
    X_train = rng.random((256, 122)).astype(np.float32)
    y_train = (rng.random(256) > 0.5).astype(np.int64)
    X_probe = rng.random((100, 122)).astype(np.float32)
    return X_train, y_train, X_probe


def test_same_seed_gives_identical_predictions():
    X_train, y_train, X_probe = _data()
    preds_a = _train_once(7, X_train, y_train, X_probe)
    preds_b = _train_once(7, X_train, y_train, X_probe)
    assert np.array_equal(preds_a, preds_b)


def test_different_seed_changes_initialisation():
    X_train, y_train, X_probe = _data()
    set_seed(7)
    state_a = {k: v.clone() for k, v in DNNModel(122).state_dict().items()}
    set_seed(8)
    state_b = {k: v.clone() for k, v in DNNModel(122).state_dict().items()}
    assert not all(torch.equal(state_a[k], state_b[k]) for k in state_a)


def test_set_seed_is_reproducible_for_numpy_and_random():
    import random

    set_seed(123)
    a = (random.random(), np.random.rand(), torch.rand(1).item())
    set_seed(123)
    b = (random.random(), np.random.rand(), torch.rand(1).item())
    assert a == b
