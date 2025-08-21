from fastapi import FastAPI
from pydantic import BaseModel
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
import os, torch

app = FastAPI(title="Day 3 - Sentiment Analysis API")

class TextInput(BaseModel):
    text: str

# Choose model: env var MODEL_ID or default HF model
MODEL_ID = os.getenv("MODEL_ID", "distilbert-base-uncased-finetuned-sst-2-english")
DEVICE = 0 if torch.cuda.is_available() else -1

# Load once at startup
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)
sentiment_pipeline = pipeline("sentiment-analysis", model=model, tokenizer=tokenizer, device=DEVICE)

@app.get("/")
def root():
    return {"message": "Welcome to Day 3 Sentiment Analysis API!", "model_id": MODEL_ID, "device": "cuda" if DEVICE == 0 else "cpu"}

@app.post("/predict")
def predict(input: TextInput):
    result = sentiment_pipeline(input.text, truncation=True)[0]
    return {"label": result["label"], "score": float(result["score"])}
