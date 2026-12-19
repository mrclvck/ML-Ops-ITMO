import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from sklearn.datasets import load_digits

import model


@pytest.mark.unit
def test_preprocess_flattens_and_scales():
    image = torch.zeros(8, 8, dtype=torch.int64)
    image[0, 0], image[1, 0] = 16, 8

    x = model.preprocess(image)

    assert x.shape == (1, 64)
    assert x.dtype == torch.float32
    assert x[0, 0] == 1
    assert x[0, 8] == 0.5
    assert x[0, 63] == 0


@pytest.mark.unit
def test_hidden_block_applies_relu():
    linear, relu = model.build_model(hidden=2)[:2]
    with torch.no_grad():
        linear.weight.zero_()
        linear.bias.copy_(torch.tensor([-2.0, 3.0]))

    output = relu(linear(torch.zeros(1, 64)))

    torch.testing.assert_close(output, torch.tensor([[0.0, 3.0]]))


@pytest.mark.smoke
def test_model_returns_ten_scores_per_image():
    net = model.build_model()
    scores = net(torch.ones(4, 64))

    assert scores.shape == (4, 10)
    assert torch.isfinite(scores).all()


@pytest.mark.integration
def test_data_loading_and_split():
    train_loader, test_loader = model.make_loaders(batch_size=64)

    for loader, size in [(train_loader, 1437), (test_loader, 360)]:
        assert isinstance(loader, torch.utils.data.DataLoader)
        assert len(loader.dataset) == size
        sizes = []
        classes = set()
        for x, y in loader:
            assert x.shape == (len(y), 64)
            assert x.dtype == torch.float32
            assert 0 <= x.min() <= x.max() <= 1
            assert y.dtype == torch.long
            sizes.append(len(y))
            classes.update(y.tolist())

        assert sizes == [64] * (size // 64) + [size % 64]
        assert classes == set(range(10))


@pytest.mark.integration
def test_training_updates_weights_and_improves_accuracy():
    initial, before = model.train(epochs=0, seed=42)
    trained, after = model.train(epochs=10, seed=42)

    assert not torch.equal(initial[0].weight, trained[0].weight)
    assert after["accuracy"] > before["accuracy"]
    assert not trained.training


@pytest.mark.e2e
def test_train_save_reload_predict(tmp_path):
    # Скрипт сохраняет веса во временной папке, не затрагивая digits.pt проекта.
    subprocess.run(
        [sys.executable, str(Path(model.__file__).resolve())],
        cwd=tmp_path,
        env={**os.environ, "OMP_NUM_THREADS": "1"},
        check=True,
        timeout=120,
    )
    net = model.build_model()
    weights = torch.load(tmp_path / "digits.pt", map_location="cpu", weights_only=True)
    net.load_state_dict(weights)
    net.eval()

    digits = load_digits()
    _, images, _, labels = model.train_test_split(
        digits.images, digits.target, test_size=0.2,
        random_state=42, stratify=digits.target,
    )
    predictions = model.predict(net, images)

    assert len(predictions) == len(labels)
    assert (labels == predictions).mean() >= 0.90
