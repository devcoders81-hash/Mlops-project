import mlflow
import mlflow.sklearn
import pandas as pd

from mlflow.models import infer_signature
class ExperimentTrackerManager:
    def __init__(self):
        mlflow.set_experiment("House Price Prediction")
        mlflow.set_tracking_uri(uri="http://localhost:5000")
    def experiment_track(self,best_params,mae,mse,rmse,r2,X_train,best_model):
        with mlflow.start_run():
            

    # Parameters
            for key, value in best_params.items():
                mlflow.log_param(key, value)

        # Metrics
            mlflow.log_metric("MAE", mae)
            mlflow.log_metric("MSE", mse)
            mlflow.log_metric("RMSE", rmse)
            mlflow.log_metric("R2", r2)

            # Model
            signature = infer_signature(
                X_train,
                best_model.predict(X_train)
            )

            mlflow.sklearn.log_model(
                sk_model=best_model,
                artifact_path="model",
                signature=signature,
                input_example=pd.DataFrame(X_train[:5])
            )

            # Artifacts
            mlflow.log_artifact("artifacts/preprocessor.pkl")
            mlflow.log_artifact("artifacts/metrics.json")