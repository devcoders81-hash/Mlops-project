import yaml
import pandas as pd
import numpy as np

class DataValidationManager:

    def __init__(self, dataframe):
        self.df = dataframe

        with open("src/config/schema.yaml") as file:
            self.schema = yaml.safe_load(file)

    # --------------------------
    # Validate Columns
    # --------------------------
    def validate_columns(self):

        expected_cols = list(self.schema["columns"].keys())

        missing_cols = [
            col for col in expected_cols
            if col not in self.df.columns
        ]

        extra_cols = [
            col for col in self.df.columns
            if col not in expected_cols
        ]

        return missing_cols, extra_cols

    # --------------------------
    # Validate Data Types
    # --------------------------
    def validate_dtypes(self):

        errors = {}

        for col, dtype in self.schema["columns"].items():

            if str(self.df[col].dtype) != dtype:
                errors[col] = {
                    "Expected": dtype,
                    "Found": str(self.df[col].dtype)
                }

        return errors

    # --------------------------
    # Missing Values
    # --------------------------
    def missing_values(self):

        return self.df.isnull().sum()

    # --------------------------
    # Duplicate Rows
    # --------------------------
    def duplicate_rows(self):

        return self.df.duplicated().sum()

    # --------------------------
    # Outlier Detection (IQR)
    # --------------------------
    def detect_outliers(self):

        numeric_cols = self.df.select_dtypes(include=np.number).columns

        outliers = {}

        for col in numeric_cols:

            Q1 = self.df[col].quantile(.25)
            Q3 = self.df[col].quantile(.75)

            IQR = Q3 - Q1

            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR

            count = self.df[
                (self.df[col] < lower) |
                (self.df[col] > upper)
            ].shape[0]

            outliers[col] = count

        return outliers

    # --------------------------
    # Run All Validation
    # --------------------------
    def run_validation(self):

        print("="*50)

        missing_cols, extra_cols = self.validate_columns()

        print("Missing Columns :", missing_cols)
        print("Extra Columns :", extra_cols)

        print("="*50)

        print("Datatype Errors")
        print(self.validate_dtypes())

        print("="*50)

        print("Missing Values")
        print(self.missing_values())

        print("="*50)

        print("Duplicate Rows :", self.duplicate_rows())

        print("="*50)

        print("Outliers")
        print(self.detect_outliers())

        print("="*50)