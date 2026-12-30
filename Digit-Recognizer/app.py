import json
import joblib
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, conlist
from ml.train import HERE, train

if not (HERE / "model.joblib").exists():
    train()
model = joblib.load(HERE / "model.joblib")
app = FastAPI(title="Digit Recognizer")

class Image(BaseModel):
    pixels: conlist(float, min_length=64, max_length=64) = Field(description="8x8 values, 0 to 16")

@app.get("/")
def page():
    return FileResponse(HERE.parent / "web" / "index.html")

@app.get("/api/metrics")
def metrics():
    return json.loads((HERE / "results.json").read_text())

@app.post("/api/predict")
def predict(img: Image):
    from fastapi import HTTPException
    if not all(0 <= v <= 16 for v in img.pixels) or not any(img.pixels):
        raise HTTPException(400, "Draw a digit first; values must be 0 to 16")
    probs = model.predict_proba([[v / 16 for v in img.pixels]])[0]
    return {"digit": int(probs.argmax()), "probabilities": [round(float(p), 4) for p in probs]}
