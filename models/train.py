# Train multiple models on the Iris dataset and log results with MLflow
import os
import mlflow
import mlflow.sklearn
import numpy as np
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

RANDOM_STATE = 42
mlflow.set_experiment("Iris_Multi_Model_Experiment")

# Loading the dataset from a CSV file
def load_data(file_path):
    print(f"Loading data from: {file_path}")
    try:
        df = pd.read_csv(file_path)
        return df
    except FileNotFoundError:
        print(f"File not found: {file_path}")
        return None

# Print current working directory for debugging
print(f"Current Working Directory: {os.getcwd()}")

# Ensure the file path is correct 
df = load_data("./data/iris.csv")
if df is not None:
    print("Data loaded successfully!")
else:
    print("Failed to load data.")

# Splitting the dataset into features and target variable
X = df.drop('target', axis=1)
y = df['target']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)


# Model dictionary with param grids
models = {
    "LogisticRegression": {
        "model": LogisticRegression(max_iter=500),
        "params": {
            "model__C": [0.01, 0.1, 1, 10],
            "model__solver": ["lbfgs"]
        }
    },
    "RandomForest": {
        "model": RandomForestClassifier(random_state=RANDOM_STATE),
        "params": {
            "model__n_estimators": [50, 100, 200],
            "model__max_depth": [None, 5, 10]
        }
    },
    "SVM": {
        "model": SVC(),
        "params": {
            "model__C": [0.1, 1, 10],
            "model__kernel": ["linear", "rbf"],
            "model__gamma": ["scale", "auto"]
        }
    },
    "KNN": {
        "model": KNeighborsClassifier(),
        "params": {
            "model__n_neighbors": [3, 5, 7, 9],
            "model__weights": ["uniform", "distance"]
        }
    }
}

best_score = 0
best_model = None
best_model_name = ""

for model_name, config in models.items():

    with mlflow.start_run(run_name=model_name):

        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("model", config["model"])
        ])

        grid = GridSearchCV(
            pipeline,
            config["params"],
            cv=5,
            scoring="accuracy",
            n_jobs=-1
        )

        grid.fit(X_train, y_train)

        best_cv_score = grid.best_score_
        best_params = grid.best_params_

        # Log to MLflow
        mlflow.log_param("model_name", model_name)
        mlflow.log_params(best_params)
        mlflow.log_metric("best_cv_accuracy", best_cv_score)

        print(f"\n{model_name}")
        print("Best CV Accuracy:", best_cv_score)
        print("Best Params:", best_params)

        if best_cv_score > best_score:
            best_score = best_cv_score
            best_model = grid.best_estimator_
            best_model_name = model_name

# Save best overall model
joblib.dump(best_model, "models/best_model.pkl")

print("\n==============================")
print("FINAL BEST MODEL:", best_model_name)
print("FINAL BEST CV SCORE:", best_score)
print("==============================")