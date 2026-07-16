from src.components.data_ingestion import DataIngestionManager
#from src.components.data_validation import DataValidationManager
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer
data_ingestion=DataIngestionManager()
df=data_ingestion.load_data()
# data_validation=DataValidationManager(df)
# data_validation.run_validation()
transformer = DataTransformation()

(
    X_train,
    X_test,
    y_train,
    y_test,
    preprocessor
) = transformer.initiate_data_transformation(df)

trainer = ModelTrainer()

best_model, metrics = trainer.initiate_model_training(
    X_train,
    X_test,
    y_train,
    y_test
)
print(best_model)
print(metrics)
