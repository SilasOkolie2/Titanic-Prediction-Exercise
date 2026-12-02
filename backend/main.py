
# Importing Dependencies
from fastapi import FastAPI
from pydantic import BaseModel, Field
import joblib
import pandas as pd


# Locate and load the trained pipeline
model = joblib.load("./models/titanic_pipeline.pkl")


# Create the FastAPI application
app = FastAPI(
    title="Titanic Survival Prediction API",
    description="This API predicts the survival of passengers on the Titanic based on their features.",
    version="1.0.0"
)


# Define the expected passenger information
class Passenger(BaseModel):
    Pclass: int = Field(ge=1, le=3)
    Sex: str = Field(..., pattern="^(male|female)$",
                     description="Sex of the passenger (male or female)")
    Age: float | None = Field(default=None, ge=0, le=100)
    SibSp: int = Field(ge=0)
    Parch: int = Field(ge=0)
    Fare: float = Field(ge=0)
    Cabin: str | None = None
    Embarked: str | None = Field(
        default=None,
        pattern="^[CQS]$",
        description="Port of embarkation: C, Q or S"
    )


# API Homepage / Health Check
@app.get("/")
def home():
    return {
        "message": "Welcome to the Titanic Survival Prediction API."
    }


# Prediction Endpoint
@app.post("/predict")
def predict_survival(passenger: Passenger):

    # Convert passenger information to a DataFrame
    passenger_data = pd.DataFrame([passenger.model_dump()])

    # Make prediction using the trained pipeline
    prediction = model.predict(passenger_data)

    # Extract the prediction result
    prediction_result = int(prediction[0])

    # Determine survival status
    result = (
        "Survived"
        if prediction_result == 1
        else "Did not survive"
    )

    # Return the prediction result
    return {
        "prediction": prediction_result,
        "result": result
    }
