import joblib
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# =====================================================
# Custom Outlier Capper
# =====================================================

class OutlierCapper(BaseEstimator, TransformerMixin):

    def __init__(self, factor=1.5):
        self.factor = factor

    def fit(self, X, y=None):

        X = pd.DataFrame(X).copy()

        self.lower_bounds_ = {}
        self.upper_bounds_ = {}

        for col in X.columns:

            Q1 = X[col].quantile(0.25)
            Q3 = X[col].quantile(0.75)

            IQR = Q3 - Q1

            self.lower_bounds_[col] = Q1 - self.factor * IQR
            self.upper_bounds_[col] = Q3 + self.factor * IQR

        return self

    def transform(self, X):

        X = pd.DataFrame(X).copy()

        for col in X.columns:

            X[col] = X[col].clip(
                self.lower_bounds_[col],
                self.upper_bounds_[col]
            )

        return X


# =====================================================
# Data Transformation
# =====================================================

class DataTransformation:

    def __init__(self):

        self.target_column = "price"

    def initiate_data_transformation(self, df):

        # -------------------------------
        # Separate Feature and Target
        # -------------------------------

        X = df.drop(columns=[self.target_column])
        y = df[self.target_column]

        # -------------------------------
        # Numerical & Categorical Columns
        # -------------------------------

        numerical_columns = X.select_dtypes(
            include=["int64", "float64"]
        ).columns.tolist()

        categorical_columns = X.select_dtypes(
            include=["object"]
        ).columns.tolist()

        # -------------------------------
        # Numerical Pipeline
        # -------------------------------

        numerical_pipeline = Pipeline(
            steps=[
                ("outlier_capper", OutlierCapper()),
                ("scaler", StandardScaler())
            ]
        )

        # -------------------------------
        # Categorical Pipeline
        # -------------------------------

        categorical_pipeline = Pipeline(
            steps=[
                (
                    "encoder",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=False
                    )
                )
            ]
        )

        # -------------------------------
        # Preprocessor
        # -------------------------------

        preprocessor = ColumnTransformer(
            transformers=[
                ("num", numerical_pipeline, numerical_columns),
                ("cat", categorical_pipeline, categorical_columns),
            ]
        )

        # -------------------------------
        # Train Test Split
        # -------------------------------

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42
        )

        # -------------------------------
        # Fit on Train
        # -------------------------------

        X_train_processed = preprocessor.fit_transform(X_train)

        # -------------------------------
        # Transform Test
        # -------------------------------

        X_test_processed = preprocessor.transform(X_test)

        # -------------------------------
        # Save Preprocessor
        # -------------------------------

        joblib.dump(preprocessor, "artifacts/preprocessor.pkl")

        return (
            X_train_processed,
            X_test_processed,
            y_train,
            y_test,
            preprocessor
        )