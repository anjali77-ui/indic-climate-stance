import tempfile
import gradio as gr
import pandas as pd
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


def _read_csv_safe(file_obj) -> pd.DataFrame:
    path = file_obj.name if hasattr(file_obj, "name") else file_obj
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path)


def _normalize_label(val) -> str:
    if pd.isna(val):
        return "none"
    s = str(val).strip().lower()
    mapping = {
        "0": "against",
        "1": "favour",
        "2": "none",
        "favor": "favour",
        "": "none",
        "nan": "none",
    }
    return mapping.get(s, s)


def on_csv_upload(file_obj):
    if file_obj is None:
        return (
            gr.update(choices=[], value=None),
            gr.update(choices=["(None)"], value="(None)"),
        )
    df = _read_csv_safe(file_obj)
    cols = list(df.columns)
    preferred = next(
        (c for c in cols if c.lower() in {"comment", "comments", "text", "sentence", "content"}),
        cols[0] if cols else None,
    )
    return (
        gr.update(choices=cols, value=preferred),
        gr.update(choices=["(None)"] + cols, value="(None)"),
    )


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


@spaces.GPU
def predict_csv(file_obj, text_col: str, label_col: str):
    if file_obj is None:
        return "Please upload a CSV file first.", None, None
    if not text_col:
        return "Please select the column containing comments.", None, None

    df = _read_csv_safe(file_obj)
    if text_col not in df.columns:
        return f"Column '{text_col}' not found in CSV.", None, None

    texts = df[text_col].fillna("").astype(str).tolist()
    preds = []
    confs = []

    batch_size = 32
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = [t.strip() if t.strip() else " " for t in texts[i : i + batch_size]]
            inputs = tokenizer(
                batch,
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding=True,
            ).to(DEVICE)
            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits, dim=1)
            pred_indices = torch.argmax(probs, dim=1).tolist()

            for row_idx, pred_idx in enumerate(pred_indices):
                if not texts[i + row_idx].strip():
                    preds.append("None")
                    confs.append(0.0)
                else:
                    preds.append(LABELS[pred_idx])
                    confs.append(round(probs[row_idx, pred_idx].item() * 100, 2))

    result_df = df.copy()
    result_df["predicted_stance"] = preds
    result_df["confidence_%"] = confs

    counts = pd.Series(preds).value_counts().to_dict()
    summary_lines = [
        f"Total rows analyzed: {len(result_df)}",
        f"Favour: {counts.get('Favour', 0)} | Against: {counts.get('Against', 0)} | None: {counts.get('None', 0)}",
    ]

    if label_col and label_col != "(None)" and label_col in result_df.columns:
        actual = result_df[label_col].apply(_normalize_label)
        predicted = result_df["predicted_stance"].str.lower()
        accuracy = round((actual == predicted).mean() * 100, 2)
        summary_lines.append(f"Accuracy vs '{label_col}': {accuracy}%")

    out_file = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
    out_path = out_file.name
    out_file.close()
    result_df.to_csv(out_path, index=False, encoding="utf-8-sig")

    return "\n".join(summary_lines), result_df, out_path


with gr.Blocks(title="Climate Stance AI") as demo:
    gr.Markdown("# 🌍 Climate Stance AI")
    gr.Markdown(
        "Powered by fine-tuned IndicBERT v2 · Detects climate stance in Hindi & Bengali comments."
    )

    with gr.Tab("Single Comment"):
        with gr.Row():
            with gr.Column():
                lang_input = gr.Dropdown(
                    ["Hindi", "Bengali"], value="Hindi", label="Comment language"
                )
                comment_input = gr.Textbox(
                    lines=4,
                    label="Your YouTube comment",
                    placeholder="अपना हिंदी या বাংলা comment यहाँ लिखें...",
                )
                with gr.Row():
                    clear_btn = gr.Button("Clear")
                    submit_btn = gr.Button("Submit", variant="primary")
            with gr.Column():
                single_result = gr.Textbox(label="Result")
                single_probs = gr.Label(label="Class Probabilities")

        submit_btn.click(
            fn=predict_stance,
            inputs=[lang_input, comment_input],
            outputs=[single_result, single_probs],
        )
        clear_btn.click(
            fn=lambda: ("", "", {}),
            inputs=None,
            outputs=[comment_input, single_result, single_probs],
        )

    with gr.Tab("CSV Upload (Batch)"):
        with gr.Row():
            with gr.Column():
                csv_input = gr.File(
                    label="Upload CSV file",
                    file_types=[".csv"],
                )
                text_col_dropdown = gr.Dropdown(
                    choices=[],
                    label="Select comment text column",
                )
                label_col_dropdown = gr.Dropdown(
                    choices=["(None)"],
                    value="(None)",
                    label="Actual label column (optional — to check accuracy)",
                )
                csv_btn = gr.Button("Analyze CSV", variant="primary")
            with gr.Column():
                csv_summary = gr.Textbox(label="Summary", lines=4)
                csv_download = gr.File(label="Download Predictions CSV")

        csv_table = gr.Dataframe(label="Predictions Preview")

        csv_input.change(
            fn=on_csv_upload,
            inputs=csv_input,
            outputs=[text_col_dropdown, label_col_dropdown],
        )
        csv_btn.click(
            fn=predict_csv,
            inputs=[csv_input, text_col_dropdown, label_col_dropdown],
            outputs=[csv_summary, csv_table, csv_download],
        )

if __name__ == "__main__":
    demo.launch()
