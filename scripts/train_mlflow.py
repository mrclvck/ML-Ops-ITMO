"""Три запуска с ручным логированием параметров, метрик и артефактов."""
import os
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.pytorch
import torch

from model import make_loaders, train

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
RUNS = [(0.01, 10, 32), (0.001, 20, 32), (0.01, 10, 64)]


def log_outputs(net, losses, test_loader):
    fig, ax = plt.subplots()
    ax.plot(range(len(losses)), losses)
    ax.set(xlabel="epoch", ylabel="train loss", title="Training loss")
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "loss.png"
        fig.savefig(path)
        mlflow.log_artifact(str(path))
    plt.close(fig)

    x, y = next(iter(test_loader))
    with torch.inference_mode():
        predictions = net(x).argmax(dim=1)
    fig, axes = plt.subplots(2, 6, figsize=(10, 4))
    for i, ax in enumerate(axes.flat):
        ax.imshow(x[i].reshape(8, 8), cmap="gray_r")
        ax.set_title(f"{y[i].item()} → {predictions[i].item()}")
        ax.axis("off")
    fig.tight_layout()
    mlflow.log_figure(fig, "predictions.png")
    plt.close(fig)
    mlflow.pytorch.log_model(net, name="model", input_example=x[:5].numpy())


def main():
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment("digits-manual")
    for lr, epochs, hidden in RUNS:
        params = dict(lr=lr, epochs=epochs, hidden=hidden, seed=42, batch_size=64)
        losses = []
        with mlflow.start_run(run_name=f"lr={lr}, hidden={hidden}"):
            mlflow.log_params(params)

            def record(epoch, loss):
                losses.append(loss)
                mlflow.log_metric("train_loss", loss, step=epoch)
                print(f"epoch {epoch + 1}: loss={loss:.4f}")

            net, metrics = train(**params, on_epoch=record)
            mlflow.log_metric("test_accuracy", metrics["accuracy"])
            _, test_loader = make_loaders(params["batch_size"], params["seed"])
            log_outputs(net, losses, test_loader)
            print(f"{params}: accuracy={metrics['accuracy']:.4f}")


if __name__ == "__main__":
    main()
