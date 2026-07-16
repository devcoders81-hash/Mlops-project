import pandas as pd
class DataIngestionManager:
    def __init__(self):
        self.file_path="artifacts/Housing.csv"
    
    def load_data(self):
        df = pd.read_csv(self.file_path)
        return df