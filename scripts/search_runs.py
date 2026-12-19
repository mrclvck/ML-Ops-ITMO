import mlflow
from train_mlflow import TRACKING_URI

mlflow.set_tracking_uri(TRACKING_URI)
runs = mlflow.search_runs(
    experiment_names=["digits-manual"],
    filter_string="attributes.status = 'FINISHED' AND metrics.test_accuracy >= 0",
    order_by=["metrics.test_accuracy DESC"],
)
if runs.empty:
    raise SystemExit("Нет завершённых запусков. Сначала запустите train_mlflow.py")
print(runs[["run_id", "params.lr", "params.hidden", "metrics.test_accuracy"]].to_string(index=False))
print("Лучший run:", runs.iloc[0]["run_id"])
