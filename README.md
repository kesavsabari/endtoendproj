# WayFound

An AI-powered learning path generator. You type a topic and it returns a
structured nine-session course, built by prompting a Groq-hosted LLM and
validating the result. It also includes a small machine-learning study that
classifies topics into eight subject domains.

## What's inside

```
WayFound/
├── main.py              FastAPI app: /, /health, /generate, /classify
├── services.py          prompt building, Groq call, JSON validation
├── models.py            Pydantic schemas for the course
├── static/              the web UI (index.html, styles.css, app.js)
├── ml/                  the topic-classifier experiment
│   ├── data/generate_data.py   builds the dataset from Groq
│   ├── baseline.py             TF-IDF + Logistic Regression
│   ├── model.py / train.py     MLP (from scratch, PyTorch)
│   ├── model_lstm.py / train_lstm.py   LSTM (from scratch)
│   └── eval.py                 confusion matrix + per-class report
└── report/              project report (.docx)
```

## Setup

1. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

2. Add your Groq API key. Copy `.env.example` to `.env` and paste a key:
   ```
   GROQ_API_KEY=your_key_here
   ```
   > A test key is provided in the project report (see the Appendix). You can
   > also get your own free key at https://console.groq.com/keys

## Run the app

```
uvicorn main:app --reload
```

Then open http://127.0.0.1:8000 in your browser, type a topic, and click
Generate.

## Run the machine-learning experiment

```
python ml/data/generate_data.py   # 1. build the dataset (uses the Groq key)
python ml/baseline.py             # 2. train + evaluate the baseline
python ml/train.py                # 3. train the MLP
python ml/eval.py                 # 4. confusion matrix + per-class report
python ml/train_lstm.py           # optional: train + evaluate the LSTM
```

## Results

| Model | Reads word order? | Test accuracy |
|-------|-------------------|---------------|
| Baseline (TF-IDF + Logistic Regression) | No | 88% |
| MLP (from scratch) | No | 81% |
| LSTM (from scratch) | Yes | 77% |

On short topics with a small dataset, the simplest model performed best. The
full write-up and discussion are in the project report.
