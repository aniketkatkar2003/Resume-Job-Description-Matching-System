# Resume Matching System (Flask)

A small Flask app that scores how well a resume matches a job description using NLP embeddings (TF‑IDF or Sentence Transformers), cosine similarity, and a simple skills gap highlighter.

## Features
- Upload **resume** and **job description** as **PDF or TXT**
- Text cleaning + tokenization
- Embedding options:
  - **TF‑IDF** (fast, no model download)
  - **Sentence embeddings** (better semantics; uses `sentence-transformers`)
- Cosine similarity score
- Highlights missing/weak skills inferred from the JD

## Quick start (macOS / zsh)

### 1) Create & activate a virtual environment
```zsh
cd "/Users/sama/Projects/sakshi/Resume Matching System"
python3 -m venv .venv
source .venv/bin/activate
```

### 2) Install dependencies
```zsh
pip install -r requirements.txt
```

### 3) Run the app
```zsh
export FLASK_APP=app.app
export FLASK_ENV=development
flask run
```

Open http://127.0.0.1:5000

## Notes
- Sentence embedding mode downloads a model the first time it’s used.
- The “skills gap” is heuristic-based (keyword + n-gram matching) and meant to be a starting point.
