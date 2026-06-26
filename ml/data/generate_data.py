"""
Build a labeled dataset of learning topics by asking Groq to generate them.
Each class gets ~250 examples → ~2000 total, balanced.
"""

import os
import json
import time
import requests
from dotenv import load_dotenv

load_dotenv()

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
MODEL = "llama-3.1-8b-instant"

# the 8 subjects we want to classify into
CLASSES = [
    "programming",
    "mathematics",
    "natural_sciences",
    "engineering",
    "languages",
    "arts_humanities",
    "business",
    "health_fitness",
]

PER_CLASS = 250
OUT_PATH = os.path.join(os.path.dirname(__file__), "topics.jsonl")


def ask_groq_for_topics(label, n):
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        raise RuntimeError("GROQ_API_KEY is not set")

    prompt = (
        f'Give me {n} short course topics about "{label.replace("_", " ")}". '
        "Each topic should be 4-12 words, realistic things a student might want to learn. "
        'Return ONLY JSON in this exact shape: {"topics": ["topic 1", "topic 2", ...]}'
    )

    body = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": "You output only valid JSON."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.9,  # higher = more variety
        "max_tokens": 2000,
        "response_format": {"type": "json_object"},
    }
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}

    r = requests.post(GROQ_URL, headers=headers, json=body, timeout=60)
    r.raise_for_status()
    data = json.loads(r.json()["choices"][0]["message"]["content"])
    return data.get("topics", [])


def main():
    seen = set()
    rows = []

    for label in CLASSES:
        print(f"Generating for {label}...", flush=True)
        collected = 0
        attempts = 0

        # keep asking until we hit PER_CLASS (after dropping dupes), or give up
        while collected < PER_CLASS and attempts < 12:
            attempts += 1
            try:
                topics = ask_groq_for_topics(label, 40)  # small batches stay under token limit
            except Exception as e:
                print(f"  attempt {attempts} failed: {e}")
                time.sleep(2)
                continue

            for t in topics:
                t = t.strip()
                key = t.lower()
                if not t or key in seen:
                    continue
                seen.add(key)
                rows.append({"text": t, "label": label})
                collected += 1
                if collected >= PER_CLASS:
                    break

            print(f"  got {collected}/{PER_CLASS}")

    # one json object per line (jsonl)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    print(f"\nDone. Wrote {len(rows)} examples to {OUT_PATH}")


if __name__ == "__main__":
    main()
