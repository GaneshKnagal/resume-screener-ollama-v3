# Agentic Resume Screening — Compact (LLM + Embeddings, No Cache/ANN)

A compact, production-lean reference implementation of an **agentic resume screener**:

- **LLM-only decisions** (Analyze → Decide via Mistral on Ollama)
- **Evidence-first analysis** (optional patch included; quotes from resume)
- **Cosine prefilter** using `jina/jina-embeddings-v2-base-en` (Ollama)
- **No cache, no ANN** (simple & auditable)
- **Natural-language feedback** with an explicit label (`approve|reject|note`) that guides decisions without changing model weights
- **Fixed directories** for JDs and Resumes; API takes only `jd_filename`

---

## ✨ Features

- **Two-step agent**:
  - `analyze()` → extracts `key_experience`, `skills_evidence` (or `skills_inferred`), `conflicts`, `risk_factors`.
  - `decide()` → returns `{ overall, axes, ci, reasoning }` using JD + analysis + a small set of **similar, labeled feedback**.
- **Embeddings-based prefilter**:
  - Rank resumes by `cosine( embed(JD), embed(resume) )` and keep top %.
  - Output shows **the global cutoff similarity** and **each candidate’s similarity & kept/skipped**.
- **Labeled feedback loop** (no fine-tuning):
  - Store `{label, feedback_text, embedding}` per JD.
  - For each resume, retrieve **top-K similar** feedback notes and pass into `decide()` to steer decisions while **avoiding overfitting**.

---

## 🧰 Requirements

- **Ollama** (local): `mistral:instruct` and `jina/jina-embeddings-v2-base-en`
- **Python 3.11** (recommended)
- Packages: `fastapi`, `uvicorn`, `requests`, `pdfminer.six`, `python-docx`, `numpy`

Install Ollama models:
```bash
ollama serve
ollama pull mistral:instruct
ollama pull jina/jina-embeddings-v2-base-en
```

Create env & install deps:
```bash
conda create -n rs-compact python=3.11 -y
conda activate rs-compact
pip install -r requirements.txt
```

---

## 🚀 Run

From the project root:
```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```
Swagger UI: <http://localhost:8000/docs>

---

## 📂 Project Layout (expected)

```
.
├─ main.py
├─ requirements.txt
├─ src/
│  └─ ars/
│     ├─ api.py                 # FastAPI endpoints
│     ├─ config.py              # Settings (dirs, models, prefilter %)
│     ├─ embeddings.py          # embed_text / normalize / cosine
│     ├─ agent/
│     │  └─ planner.py          # analyze() and decide() via Ollama
│     ├─ io/
│     │  └─ ingest.py           # txt/pdf/docx → text
│     └─ store/
│        └─ feedback.py         # labeled feedback store + retrieval
├─ data/
│  ├─ jds/                      # put JD files here (txt/pdf/docx)
│  ├─ resumes/                  # put all resumes here (txt/pdf/docx)
│  └─ feedback/feedback.jsonl   # appended as feedback comes in
└─ README.md
```

---

## 🔌 API

### Health
```http
GET /health
```
Response:
```json
{"status":"ok","jd_dir":"data/jds","resumes_dir":"data/resumes"}
```

### Match
```http
POST /api/match
Content-Type: application/json

{ "jd_filename": "jd_ml_engineer.txt" }
```
Response includes:
- `cutoff_similarity`: global similarity cutoff used for prefilter.
- Per candidate:
```json
{
  "candidate": "candidate_1.txt",
  "prefilter": { "similarity": 0.8123, "kept": true, "cutoff": 0.7345 },
  "analysis": {...},
  "decision": {...}
}
```
- Short **instructions** block:
  - `scoring_formula`: LLM-driven (no deterministic math)
  - `prefilter_rule`: cosine-based keep-top-pct
  - `feedback_learning`: how labeled feedback steers decisions

### Feedback (natural language + explicit label)
```http
POST /api/feedback_nl
Content-Type: application/json

{
  "jd_filename": "jd_ml_engineer.txt",
  "candidate": "candidate_2.txt",
  "label": "approve",
  "feedback_text": "Great hands-on RAG deployment and FastAPI production readiness."
}
```
- Stored as a JSON line with `{ts, jd_id, candidate, label, feedback_text, embedding}`.
- Later retrieved by **semantic similarity** to guide `decide()`.

---

## 🧠 Evidence-based Skills (optional, recommended)

To avoid hallucinated tools/skills, switch to **evidence-only** extraction:

- In `src/ars/agent/planner.py`, set the analysis prompt to return:
```json
"skills_evidence": [ { "skill": "Python", "evidence": "quoted line from resume" }, ... ]
```
- And update downstream decision prompt to **weight evidence-backed skills**.

A ready-to-paste `planner.py` with `skills_evidence` is provided in your chat history and can replace your current file.

---

## ⚖️ Design Notes (very short)

- **Agent Autonomy**: LLM fully makes `{overall, axes, ci, reasoning}` decisions. Human feedback enters as **context**, not weights.
- **Interpretability**: Require **quoted evidence** for skills; expose **similarity & cutoff**; return **CI band**.
- **Continuous Learning**: Time-limited, **label-aware** feedback retrieval by similarity; avoids catastrophic forgetting (no fine-tuning).
- **Scalability**: Embeddings let you **pre-filter**; switch `keep_top_pct` or adopt a **fixed min similarity** for stricter cuts.

---

## 🧪 Quick curl examples

```bash
# Health
curl http://127.0.0.1:8000/health

# Match
curl -X POST http://127.0.0.1:8000/api/match   -H "Content-Type: application/json"   -d "{"jd_filename":"jd_ml_engineer.txt"}"

# Feedback
curl -X POST http://127.0.0.1:8000/api/feedback_nl   -H "Content-Type: application/json"   -d @- <<'JSON'
{
  "jd_filename": "jd_ml_engineer.txt",
  "candidate": "candidate_2.txt",
  "label": "approve",
  "feedback_text": "Great hands-on RAG deployment and FastAPI production readiness."
}
JSON
```

---

## 🛡️ Security & Data Hygiene

- Do **not** commit private resumes/JDs. Use `.gitignore` and store datasets separately.
- Keep API behind your network; no auth is included in this compact reference.

---

## 🧭 Troubleshooting

- **405 on /api/chat or /api/embeddings** → wrong method or server not running. Start Ollama: `ollama serve`.
- **Model not found** → pull it: `ollama pull mistral:instruct` or `jina/jina-embeddings-v2-base-en`.
- **PDF not parsed** → ensure `pdfminer.six` is installed; try a `.txt` export as a sanity check.
- **Long resumes** → we truncate head/tail to stay within context.

---

## 📝 License

MIT © 2025 Ganesh Kumar Nagal
