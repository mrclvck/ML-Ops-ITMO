"""Сравнение с автологированием Lightning."""
import lightning as L
import mlflow
import mlflow.pytorch
import torch
from torch import nn

from model import build_model, make_loaders
from train_mlflow import RUNS, TRACKING_URI


class DigitsModel(L.LightningModule):
    def __init__(self, hidden, lr):
        super().__init__()
        self.save_hyperparameters()
        self.net = build_model(hidden)
        self.loss_fn = nn.CrossEntropyLoss()

    def forward(self, x):
        return self.net(x)

    def training_step(self, batch, batch_idx):
        x, y = batch
        loss = self.loss_fn(self(x), y)
        self.log("train_loss", loss, on_step=False, on_epoch=True, batch_size=len(y))
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        self.log("val_loss", self.loss_fn(logits, y), batch_size=len(y))
        self.log("val_accuracy", (logits.argmax(1) == y).float().mean(), batch_size=len(y))

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.lr)


def main():
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment("digits-autolog")
    mlflow.pytorch.autolog()
    for lr, epochs, hidden in RUNS:
        L.seed_everything(42)
        train_loader, val_loader = make_loaders(batch_size=64, seed=42)
        net = DigitsModel(hidden, lr)
        trainer = L.Trainer(max_epochs=epochs, accelerator="cpu", devices=1,
                            enable_progress_bar=False, logger=False)
        with mlflow.start_run(run_name=f"lr={lr}, hidden={hidden}"):
            mlflow.log_params({"lr": lr, "hidden": hidden, "epochs": epochs, "batch_size": 64, "seed": 42})
            trainer.fit(net, train_loader, val_loader)


if __name__ == "__main__":
    main()
