import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI

from src.predict import predict_one, load
from .schemas import Applicant, Prediction

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("credit-api")
@asynccontextmanager
async def lifespan(_):
    load()  # fail fast if the model artifact is missing
    yield


app = FastAPI(title="Credit Scoring API", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=Prediction)
def predict(a: Applicant):
    out = predict_one(a.model_dump(by_alias=True))
    # Log prediction (no PII in this dataset) -> feeds drift monitoring
    log.info("prediction score=%s decision=%s", out["score"], out["decision"])
    return out
