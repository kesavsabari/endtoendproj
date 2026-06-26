import os
import joblib
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from models import GenerateRequest, LearningPath
from services import call_groq, validate_path

app = FastAPI(title="WayFound")

# serve css/js from the static folder at /static/...
app.mount("/static", StaticFiles(directory="static"), name="static")

# load the trained baseline classifier once at startup (None if not trained yet)
_clf_path = os.path.join(os.path.dirname(__file__), "ml", "baseline.joblib")
classifier = joblib.load(_clf_path) if os.path.exists(_clf_path) else None


@app.get("/")
def index():
    return FileResponse("static/index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/classify")
def classify(req: GenerateRequest):
    if classifier is None:
        raise HTTPException(503, "Classifier not trained yet")
    label = classifier.predict([req.topic])[0]
    confidence = float(classifier.predict_proba([req.topic]).max())
    return {"label": label, "confidence": confidence}


@app.post("/generate", response_model=LearningPath)
def generate(req: GenerateRequest):
    last_err = None

    # try once, then retry up to 2 more times if the model gives us bad json
    for attempt in range(3):
        try:
            raw = call_groq(req.topic)
            return validate_path(raw)
        except ValueError as e:
            last_err = e  
            continue
        except RuntimeError as e:
            # missing api key etc - retrying won't help
            raise HTTPException(500, str(e))
        except Exception as e:
            raise HTTPException(502, f"Groq request failed: {e}")

    raise HTTPException(502, f"Couldn't get valid output after 3 tries: {last_err}")
