

import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

app = FastAPI(title="Climate Stance AI")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_PATH = os.path.dirname(os.path.abspath(__file__))

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    local_files_only=True
)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH,
    local_files_only=True,
    use_kernels=False
)

model.eval()

# Verify these label mappings against your training code
LABELS = {
    0: "Against",
    1: "Favour",
    2: "None"
}

class CommentRequest(BaseModel):
    text: str

@app.get("/")
def home():
    return FileResponse(os.path.join(MODEL_PATH, "index.html"))

@app.get("/style.css")
def styles():
    return FileResponse(os.path.join(MODEL_PATH, "style.css"))

@app.get("/script.js")
def script():
    return FileResponse(os.path.join(MODEL_PATH, "script.js"))

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/predict")
def predict(request: CommentRequest):
    text = request.text.strip()

    if not text:
        raise HTTPException(400, "Please enter a comment")

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=512,
        padding=True
    )

    with torch.no_grad():
        outputs = model(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=1)[0]

    prediction = int(torch.argmax(probabilities))

    return {
        "comment": text,
        "prediction": LABELS[prediction],
        "confidence": round(probabilities[prediction].item() * 100, 2)
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
