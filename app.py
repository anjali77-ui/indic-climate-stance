import gradio as gr
import spaces
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_ID = "Priya0000000/indic-climate-stance-model"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_ID,
    use_kernels=False,
).to(DEVICE)
model.eval()

LABELS = {
    0: "Against",
    1: "Favour",
    2: "None",
}


@spaces.GPU
def predict_stance(language: str, text: str):
    text = (text or "").strip()
    if not text:
        return "Please enter a comment first.", {}

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=512,
        padding=True,
    ).to(DEVICE)

    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1)[0]

    pred_idx = int(torch.argmax(probs))
    confidence = round(probs[pred_idx].item() * 100, 2)
    summary = f"Prediction ({language}): {LABELS[pred_idx]} | Confidence: {confidence}%"
    scores = {LABELS[i]: float(probs[i].item()) for i in range(len(LABELS))}
    return summary, scores


demo = gr.Interface(
    fn=predict_stance,
    inputs=[
        gr.Dropdown(["Hindi", "Bengali"], value="Hindi", label="Comment language"),
        gr.Textbox(
            lines=4,
            label="Your YouTube comment",
            placeholder="अपना हिंदी या বাংলা comment यहाँ लिखें...",
        ),
    ],
    outputs=[
        gr.Textbox(label="Result"),
        gr.Label(label="Class Probabilities"),
    ],
    title="🌍 Climate Stance AI",
    description="Powered by fine-tuned IndicBERT v2 · Detects climate stance in Hindi & Bengali comments.",
)

if __name__ == "__main__":
    demo.launch()
