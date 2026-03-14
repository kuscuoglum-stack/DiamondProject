import pandas as pd
import uvicorn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
from fastapi import FastAPI, Request
from pydantic import BaseModel
from fastapi.responses import HTMLResponse

from fastapi.templating import Jinja2Templates


app = FastAPI()
templates = Jinja2Templates(directory="templates")

with open("30-diamond_model_complete.pkl", "rb") as f:
    saved_data = pickle.load(f)
    model = saved_data["model"]
    encoders = saved_data["encoders"]

    scaler = saved_data["scaler"]

class DiamondFeatures(BaseModel):
    carat:float
    cut:str
    color:str
    clarity:str
    depth:float
    table:float
    x:float
    y:float
    z:float



@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/predict")
async def predict(features: DiamondFeatures):
    # Create a DataFrame with the input features
    input_data = pd.DataFrame([features.model_dump()])

    # Apply label encoding using the saved encoders
    for col in ['cut', 'color', 'clarity']:
        input_data[col] = encoders[col].transform(input_data[col])

    # Apply standard scaling using the saved scaler
    input_scaled = scaler.transform(input_data)

    # Make prediction
    prediction = model.predict(input_scaled)[0]

    return {"predicted_price": float(prediction)}