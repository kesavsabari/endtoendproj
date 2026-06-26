import os
import json
import requests
from dotenv import load_dotenv

from models import LearningPath

load_dotenv()  # read GROQ_API_KEY from .env

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
MODEL = "llama-3.1-8b-instant"


SCHEMA_HINT = """{
  "topic": "string",
  "overview": "string",
  "phases": [
    {"name": "string", "description": "string", "session_numbers": [1, 2, 3]}
  ],
  "sessions": [
    {
      "number": 1,
      "title": "string",
      "objective": "string",
      "topics": ["string"],
      "exercises": [
        {"title": "string", "description": "string", "difficulty": "beginner|intermediate|advanced"}
      ],
      "estimated_minutes": 60
    }
  ]
}"""


def build_prompt(topic):
    return (
        f'Design a complete learning path for: "{topic}".\n\n'
        "It must have exactly 9 sessions numbered 1-9, going from basics to advanced. "
        "Group them into 2-4 phases, and give every session at least one exercise.\n\n"
        "Return ONLY JSON in this shape:\n"
        f"{SCHEMA_HINT}"
    )


def call_groq(topic):
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        raise RuntimeError("GROQ_API_KEY is not set")

    body = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": "You only output valid JSON. No markdown, no commentary."},
            {"role": "user", "content": build_prompt(topic)},
        ],
        "temperature": 0.7,
        "response_format": {"type": "json_object"},
    }
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}

    resp = requests.post(GROQ_URL, headers=headers, json=body, timeout=60)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def validate_path(raw):
    text = raw.strip()

    # the model loves wrapping json in ```json ... ``` even when i say not to
    if text.startswith("```"):
        lines = text.splitlines()[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"not valid json: {e}")

    # treat a schema mismatch as a retry-able error too
    try:
        return LearningPath.model_validate(data)
    except Exception as e:
        raise ValueError(f"json didn't match schema: {e}")
