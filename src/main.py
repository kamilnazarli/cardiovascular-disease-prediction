"""Main application entry point defining and serving API endpoints"""


from fastapi import FastAPI

from src.schemas import PatientIn, PatientOut
from src.predict import predict_sample
from src.validation import check_out_range

app = FastAPI()

@app.get("/")
async def root():
    return { "name": "Disease prediction", "version": "1.0"}

@app.post("/predict")
async def predict_patient(patient: PatientIn):

    return predict_sample(patient)



