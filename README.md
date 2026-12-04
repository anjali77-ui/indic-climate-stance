---
title: Climate Stance AI
emoji: 🌍
colorFrom: green
colorTo: blue
sdk: gradio
app_file: app.py
pinned: false
---
# Multilingual Climate Stance Detection

## About the Project

This project uses a fine-tuned **IndicBERT v2 model** to detect climate-related opinions in Hindi and Bengali social media comments.

The model analyzes comments and predicts their climate stance through a simple web application.

## Dataset

The project uses an AI-generated multilingual dataset.

| Details | Information |
|---|---|
| Total Samples | 1,002 |
| Languages | Hindi and Bengali |
| Hindi Samples | 501 |
| Bengali Samples | 501 |
| Training | 702 |
| Validation | 150 |
| Testing | 150 |

**Dataset Labels:** Against, Favour, and blank/missing labels.

## Model

- **Model:** Fine-tuned IndicBERT v2
- **Architecture:** BERT Sequence Classification
- **Framework:** PyTorch
- **Model Weights:** `model.safetensors`
- **Task:** Multilingual Climate Stance Detection

## Technologies Used

Python, PyTorch, Hugging Face Transformers, FastAPI, Uvicorn, HTML, CSS, JavaScript and Git LFS.

## Project Structure

```text
indic-climate-stance/
├── app.py
├── index.html
├── style.css
├── script.js
├── requirements.txt
├── config.json
├── model.safetensors
├── tokenizer.json
├── tokenizer_config.json
└── README.md
```

## Installation and Usage

**1. Clone the repository**

```bash
git lfs install
git clone https://github.com/anjali77-ui/indic-climate-stance.git
cd indic-climate-stance
```

**2. Create and activate virtual environment**

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Run the application**

```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```

Open the application:

http://127.0.0.1:8000

API documentation:

http://127.0.0.1:8000/docs

## Prediction API

**Endpoint:** `POST /predict`

Example input:

```json
{
  "text": "Climate change is a serious problem."
}
```

The API returns the predicted stance and confidence score.

## Future Scope

- Support more Indian languages.
- Improve model accuracy.
- Expand the dataset.
- Deploy the application for public access.

## References

- [IndicBERT v2](https://huggingface.co/ai4bharat/IndicBERTv2-MLM-only)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers)
- [FastAPI](https://fastapi.tiangolo.com/)
