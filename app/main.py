from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import joblib
import numpy as np
import os
import logging
import time
import sys
from datetime import datetime

# Configure logging
LOG_DIR = "logs"
if not os.path.exists(LOG_DIR):
    os.makedirs(LOG_DIR)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(os.path.join(LOG_DIR, "ml_api.log")),
        logging.StreamHandler(sys.stdout)
    ]
)

logger = logging.getLogger(__name__)

app = FastAPI(title="Iris MLOps UI")

# Ensure the static directory exists before mounting
if not os.path.exists("app/static"):
    os.makedirs("app/static")

app.mount("/static", StaticFiles(directory="app/static"), name="static")

templates = Jinja2Templates(directory="app/templates")

try:
    model = joblib.load("models/best_model.pkl")
    logger.info("Model loaded successfully from models/best_model.pkl")
except Exception as e:
    logger.error(f"Failed to load model: {e}")
    raise e

class_names = ["Setosa", "Versicolor", "Virginica"]

@app.on_event("startup")
async def startup_event():
    logger.info("Application startup complete. API is ready to receive requests.")

@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    return RedirectResponse(url="/static/favicon.ico")

@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    logger.info("Home page accessed.")
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/predict", response_class=HTMLResponse)
def predict(
    request: Request,
    sepal_length: float = Form(...),
    sepal_width: float = Form(...),
    petal_length: float = Form(...),
    petal_width: float = Form(...)
):
    start_time = time.time()
    logger.info(f"Prediction request received. Features: [SL={sepal_length}, SW={sepal_width}, PL={petal_length}, PW={petal_width}]")

    try:
        data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
        prediction = model.predict(data)[0]
        result = class_names[prediction]
        
        # Calculate inference time in milliseconds
        inference_time = (time.time() - start_time) * 1000
        
        logger.info(f"Prediction success: {result}. Inference time: {inference_time:.2f}ms")

        return templates.TemplateResponse(
            "index.html",
            {
                "request": request,
                "prediction": result,
                "sepal_length": sepal_length,
                "sepal_width": sepal_width,
                "petal_length": petal_length,
                "petal_width": petal_width,
            }
        )
    except Exception as e:
        logger.error(f"Prediction failed: {str(e)}", exc_info=True)
        return templates.TemplateResponse(
            "index.html",
            {
                "request": request,
                "error": "An error occurred during prediction. Please check logs.",
                "sepal_length": sepal_length,
                "sepal_width": sepal_width,
                "petal_length": petal_length,
                "petal_width": petal_width,
            }
        )