# 🚀 Iris MLOps Pipeline – End-to-End ML Deployment

An industry-style Machine Learning Operations (MLOps) project demonstrating:

✔ Experiment Tracking with MLflow  
✔ Model Selection & Hyperparameter Tuning  
✔ API Deployment with FastAPI  
✔ Logging & Monitoring  
✔ Production-ready structure  

This project simulates a real-world ML system lifecycle.

## 📌 Project Overview

The goal of this project is to build a robust machine learning system that can accurately classify Iris flowers into three species: *Setosa*, *Versicolor*, and *Virginica*.

Key features include:
*   **Exploratory Data Analysis (EDA):** In-depth analysis of the Iris dataset using Jupyter Notebooks.
*   **Model Training & Selection:** Automated training of multiple algorithms (Logistic Regression, Random Forest, SVM, KNN) with hyperparameter tuning via GridSearchCV.
*   **Experiment Tracking:** Integration with **MLflow** to log parameters, metrics, and models for reproducibility.
*   **Model Deployment:** A **FastAPI** web application serving the best-performing model with a user-friendly interface.
*   **Logging:** Comprehensive logging for monitoring application health and prediction requests.

## 📂 Directory Structure

```
iris_mlops/
├── app/
│   ├── main.py                 # FastAPI application entry point
│   ├── static/                 # Static assets (CSS, images, favicon)
│   └── templates/              # HTML templates for the UI
├── data/
│   └── iris.csv                # The Iris dataset
├── logs/
│   └── ml_api.log              # Application logs
├── models/
│   ├── best_model.pkl          # Serialized best-performing model
│   ├── logistic_classification.py # Standalone script for Logistic Regression analysis
│   └── train.py                # Main training pipeline with MLflow integration
├── notebook/
│   └── 01_EDA.ipynb            # Jupyter notebook for EDA
└── mlflow.db                   # MLflow SQLite database for experiment tracking
```

## 🛠️ Tech Stack

*   **Language:** Python 3.8+
*   **Web Framework:** FastAPI, Uvicorn
*   **Machine Learning:** Scikit-learn, Pandas, NumPy, Joblib
*   **Experiment Tracking:** MLflow
*   **Visualization:** Matplotlib, Seaborn
*   **Templating:** Jinja2

## 🚀 Getting Started

### Prerequisites

Ensure you have Python installed. It is recommended to use a virtual environment.

### Installation

1.  Clone the repository:
    ```bash
    git clone <repository-url>
    cd iris_mlops
    ```

2.  Install the required dependencies:
    ```bash
    pip install -r requirements.txt
    ```

## 📊 Usage

### 1. Exploratory Data Analysis (EDA)

Explore the dataset and visualize relationships between features using the Jupyter Notebook:

```bash
jupyter notebook notebook/01_EDA.ipynb
```

### 2. Model Training & Evaluation

Run the training pipeline to train multiple models, tune hyperparameters, and log experiments to MLflow. The script automatically saves the best model to `models/best_model.pkl`.

```bash
python models/train.py
```

To view the MLflow UI and compare experiments:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
Access the MLflow dashboard at `http://127.0.0.1:5000`.

### 3. Running the Web Application

Start the FastAPI server to serve the model:

```bash
uvicorn app.main:app --reload
```

The application will be available at `http://127.0.0.1:8000`.

*   **Home Page:** Visit `http://127.0.0.1:8000/` to use the prediction interface.
*   **API Documentation:** Visit `http://127.0.0.1:8000/docs` for the interactive Swagger UI.

## 📝 API Endpoints

*   `GET /`: Renders the home page with the prediction form.
*   `POST /predict`: Accepts form data (sepal_length, sepal_width, petal_length, petal_width) and returns the predicted Iris species.

## 📈 Logging

Application logs, including startup events, prediction requests, and errors, are stored in `logs/ml_api.log`.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

[MIT License](LICENSE)
