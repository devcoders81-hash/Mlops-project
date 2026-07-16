import json
import joblib
import numpy as np
from src.utils.experiment_tracker import ExperimentTrackerManager
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV

from sklearn.linear_model import (LinearRegression,Ridge, Lasso)
from xgboost import XGBRegressor
from sklearn.tree import DecisionTreeRegressor

from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    root_mean_squared_error
)


class ModelTrainer:

    def __init__(self):

        self.pipeline = Pipeline([
            ("model", Ridge())
        ])
        self.experiment_track=ExperimentTrackerManager()
        self.param_grid = [

    # -----------------------
    # Linear Regression
    # -----------------------
    {
        "model": [
            LinearRegression()
        ]
    },

    # -----------------------
    # Ridge
    # -----------------------
    {
        "model": [
            Ridge(random_state=42)
        ],
        "model__alpha": [0.01, 0.1, 1, 10]
    },

    # -----------------------
    # Lasso
    # -----------------------
    {
        "model": [
            Lasso(random_state=42)
        ],
        "model__alpha": [0.001, 0.01, 0.1, 1]
    },

    # -----------------------
    # Decision Tree
    # -----------------------
    {
        "model": [
            DecisionTreeRegressor(random_state=42)
        ],
        "model__criterion": [
            "squared_error",
            "friedman_mse"
        ],
        "model__max_depth": [
            None,
            5,
            10,
            20
        ],
        "model__min_samples_split": [
            2,
            5,
            10
        ]
    },

    # -----------------------
    # Random Forest
    # -----------------------
    {
        "model": [
            RandomForestRegressor(random_state=42)
        ],
        "model__n_estimators": [
            100,
            200,
            300
        ],
        "model__max_depth": [
            None,
            10,
            20
        ],
        "model__min_samples_split": [
            2,
            5
        ],
        "model__max_features": [
            "sqrt",
            "log2"
        ]
    },

    # -----------------------
    # XGBoost
    # -----------------------
    {
        "model": [
            XGBRegressor(
                objective="reg:squarederror",
                random_state=42,
                n_jobs=-1
            )
        ],
        "model__n_estimators": [
            200,
            500
        ],
        "model__learning_rate": [
            0.05,
            0.1
        ],
        "model__max_depth": [
            3,
            5,
            7
        ],
        "model__subsample": [
            0.8,
            1.0
        ],
        "model__colsample_bytree": [
            0.8,
            1.0
        ]
    }

]

    

    def initiate_model_training(
        self,
        X_train,
        X_test,
        y_train,
        y_test
    ):
    
        grid = GridSearchCV(
            estimator=self.pipeline,
            param_grid=self.param_grid,
            cv=5,
            scoring="neg_root_mean_squared_error",
            n_jobs=-1,
            verbose=2
        )
    
        grid.fit(X_train, y_train)
    
        # -----------------------------
        # Best Model
        # -----------------------------
        best_model = grid.best_estimator_
    
        y_pred = best_model.predict(X_test)
    
        # -----------------------------
        # Evaluation Metrics
        # -----------------------------
        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = root_mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
    
        # -----------------------------
        # Best Parameters
        # -----------------------------
        best_params = grid.best_params_.copy()
    
        # Convert model object into string
        best_params["model"] = type(best_params["model"]).__name__
        self.experiment_track.experiment_track(best_params,mae,mse,rmse,X_train,best_model)
        # -----------------------------
        # Results Dictionary
        # -----------------------------
        metrics = {
            "best_model": type(best_model.named_steps["model"]).__name__,
            "best_cv_score_rmse": abs(grid.best_score_),
            "best_parameters": best_params,
            "test_metrics": {
                "MAE": float(mae),
                "MSE": float(mse),
                "RMSE": float(rmse),
                "R2": float(r2)
            }
        }

        # -----------------------------
        # Print Results
        # -----------------------------
        print("=" * 60)
        print("Best Model :", metrics["best_model"])
        print("Best CV RMSE :", metrics["best_cv_score_rmse"])
        print("Best Parameters :")
        print(best_params)
    
        print("\nTest Metrics")
        print(f"MAE  : {mae:.4f}")
        print(f"MSE  : {mse:.4f}")
        print(f"RMSE : {rmse:.4f}")
        print(f"R2   : {r2:.4f}")
        print("=" * 60)
    
        # -----------------------------
        # Save Best Model
        # -----------------------------
        joblib.dump(
            best_model,
            "artifacts/best_model.pkl"
        )
    
        # -----------------------------
        # Save Metrics
        # -----------------------------
        with open(
            "artifacts/metrics.json",
            "w"
        ) as file:
    
            json.dump(
                metrics,
                file,
                indent=4
            )
    
        return best_model, metrics