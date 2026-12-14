import numpy as np

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

class EvaluationEngine:

    def __init__(self, X_test, y_test, task_type):
        
        if X_test is None or y_test is None:
            raise ValueError("Test data cannot be None.")

        if len(X_test) == 0 or len(y_test) == 0:
            raise ValueError("Test data cannot be empty.")

        if len(X_test) != len(y_test):
            raise ValueError("X_test and y_test must contain the same number of rows.")

        if task_type not in {
            "classification", "regression"
        }:
            raise ValueError(
                "task_type must be either 'classification' or 'regression'."
            )

        self.X_test = X_test
        self.y_test = y_test
        self.task_type = task_type

        self.evaluation_results = {}

    def evaluate_model(self, model_name, model):
        """Evaluates one trained model."""

        if not isinstance(model_name, str):
            raise TypeError("model_name must be a string.")

        if model is None:
            raise ValueError("A trained model must be provided.")

        try:
            predictions = model.predict(self.X_test)
        except Exception as error:
            raise RuntimeError(
                f"Prediction failed for model '{model_name}': {error}"
            ) from error

        if len(predictions) != len(self.y_test):
            raise RuntimeError(
                "Prediction count does not match the number of test targets."
            )

        if self.task_type == "classification":
            result = self.evaluate_classification(model_name, predictions)
        else:
            result = self.evaluate_regression(model_name, predictions)

        self.evaluation_results[model_name] = result

        return result

    def evaluate_classification(self, model_name, predictions):
        """Calculates classification metrics."""

        result = {
            "model_name": model_name,
            "task_type": "classification",

            "accuracy": float(
                accuracy_score(self.y_test, predictions)
            ),

            "balanced_accuracy": float(
                balanced_accuracy_score(self.y_test, predictions)
            ),

            "precision_weighted": float(precision_score(self.y_test, predictions, average="weighted", zero_division=0)),

            "recall_weighted": float(recall_score(self.y_test, predictions, average="weighted", zero_division=0)),

            "f1_weighted": float(f1_score(self.y_test, predictions, average="weighted", zero_division=0)),

            "f1_macro": float(f1_score(self.y_test, predictions, average="macro", zero_division=0)),

            "confusion_matrix": confusion_matrix(self.y_test, predictions).tolist(),

            "test_rows": len(self.y_test)
        }

        return result

    def evaluate_regression(self, model_name, predictions):
        """Calculates regressoin metrics."""

        mse = mean_squared_error(self.y_test, predictions)

        result = {
            "model_name": model_name,
            "task_type": "regression",

            "mae": mean_absolute_error(self.y_test, predictions),

            "mse": float(mse),

            "rmse": float(np.sqrt(mse)),

            "r2": float(r2_score(self.y_test, predictions)),

            "test_rows": len(self.y_test)
        }

        return result

    def evaluate_models(self, trained_models):
        """Evaluates and ranks multiple trained models"""

        if not isinstance(trained_models, dict):
            raise TypeError("trained_models must be provided as a dictionary.")

        if not trained_models:
            raise ValueError("trained_models cannot be empty.")

        results = []

        for model_name, model in trained_models.items():

            result = self.evaluate_model(model_name, model)
            results.append(result)

        if self.task_type == "classification":
            ranking_metric = "f1_weighted"
            
            results.sort(
                key=lambda result:
                    result["f1_weighted"], 
                reverse=True
            )
        elif self.task_type == "regression":
            ranking_metric = "r2"

            results.sort(
                key=lambda result: 
                    result["r2"], 
                reverse=True
            )

        else:
            raise ValueError(f"Unsupported task type '{self.task_type}'")

        return {
            "task_type": self.task_type,
            "ranking_metric": ranking_metric,
            "models": results
        }