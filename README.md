# Agentic RAG Post-Op Triage Support System

[![ci](https://github.com/loka0001/Medical-Agentic-RAG/actions/workflows/ci.yml/badge.svg)](https://github.com/loka0001/Medical-Agentic-RAG/actions/workflows/ci.yml)

AI-assisted post-operative triage and recovery follow-up system.

**[Live demo](https://medical-agentic-rag.vercel.app)**: shared by all visitors and reset without notice. Do not enter real patient data.

![The dashboard after a patient update is routed to doctor review](docs/dashboard.png)

## Why it matters

After surgery, patients report symptoms in their own words and most are routine. The risk is the one that is not. This sorts updates into routine guidance, doctor review or emergency advice, and keeps a doctor in the loop.

## How it works

```mermaid
flowchart LR
  P[Patient update] --> I[Structure the report] --> M[Mediator]
  K[(Protocols)] --> M
  M -->|Low| F[Plan delivered]
  M -->|Moderate / High| D[Doctor review] --> F
  M -->|Critical| E[Emergency advice]
  F -->|follow-up| M
```

The risk level comes first from rules that look for warning signs in English and Arabic, in both the patient's own words and the structured report. A language model, when configured, can raise the level but never lower it.


## What this system is

- A FastAPI application for post-operative triage support
- A workflow that helps route patients into low-risk guidance, doctor review, or emergency escalation
- A recovery follow-up tool that stores case history and supports doctor feedback
- A document-grounded RAG tool for uploaded protocols and recovery guidance

## What this system is not

- Not a diagnosis system
- Not a treatment engine
- Not an autonomous doctor
- Not a production medical device
- Not GraphRAG
- Not a complex hospital EMR

## Core product flow

1. Start the server
2. Open the dashboard
3. Upload or ingest protocols if needed
4. Submit a patient update
5. Read the triage result
   - Low -> plan delivered
   - Moderate/High -> doctor review required
   - Critical -> emergency escalation
6. Doctor reviews pending cases if needed
7. Patient sends follow-up updates after a plan is delivered
8. Use RAG search or grounded answers to inspect uploaded protocols

## How RAG works

`RagService` supports four retrieval modes. `faiss_openai` needs an API key plus `faiss-cpu` and `langchain-community`; `faiss_local` needs `sentence-transformers` with a model already downloaded. Without them it uses TF-IDF, which is what the live demo runs:

- `faiss_openai`
- `faiss_local`
- `tfidf_vector`
- `keyword_emergency`

The service keeps:

- built-in post-operative guidance
- manually ingested text
- uploaded TXT, MD, and PDF text

RAG is used in two places:

1. `MediatorAgent` decision support
2. Direct document-grounded Q&A through `/api/rag/answer`

Uploaded entries are persisted in `data/rag_entries.json` (or under `DATA_DIR`). If nothing matches a question, the answer says so.

## Upload behavior

Supported uploads:

- `.txt`
- `.md`
- `.pdf`

If a PDF has no extractable text:

- the API still returns `200`
- `chunks_added` will be `0`
- the response includes:
  `No extractable text found. Scanned PDFs require OCR, which is not enabled.`

Files are limited to 5 MB. This project does not include OCR.

## Fallback behavior

- If cloud LLM access fails, patient-facing and structuring agents fall back safely
- If cloud embeddings fail, RAG falls back to local vector retrieval or TF-IDF
- `keyword_emergency` is the last-resort fallback only

## Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/` | Dashboard |
| GET | `/health` | App + RAG + storage health |
| GET | `/api/system/state` | Pending cases, RAG health, storage counts |
| POST | `/api/patient/submit` | Submit a new patient update |
| POST | `/api/doctor/feedback` | Submit doctor review for a pending case |
| POST | `/api/patient/feedback` | Submit patient follow-up |
| POST | `/api/rag/ingest` | Ingest manual text into RAG |
| POST | `/api/rag/upload` | Upload TXT/MD/PDF into RAG |
| GET | `/api/rag/search` | Search knowledge chunks |
| POST | `/api/rag/answer` | Ask a grounded question from retrieved chunks |
| GET | `/api/rag/documents` | Show indexed and stored documents |
| GET | `/api/cases/{patient_id}` | Show patient history |

## How to run

Python 3.10 or later.

```bash
pip install -r requirements.txt
cp .env.example .env      # keys are optional
uvicorn api.app:app --reload
```

Open:

- [http://127.0.0.1:8000/](http://127.0.0.1:8000/)

## Example requests

### Patient submit

```json
POST /api/patient/submit
{
  "patient_info": {
    "patient_id": "test-low",
    "age": 56
  },
  "symptoms": "mild soreness only",
  "surgery_protocol": "knee arthroscopy",
  "medications": "ibuprofen"
}
```

### Doctor feedback

```json
POST /api/doctor/feedback
{
  "patient_id": "test-mod",
  "instructions": "Reviewed. Continue monitoring temperature and wound changes.",
  "risk_override": "Moderate"
}
```

### RAG ingest

```json
POST /api/rag/ingest
{
  "text": "Patients with knee replacement should avoid stairs for 6 weeks.",
  "source": "knee-protocol"
}
```

### RAG answer

```json
POST /api/rag/answer
{
  "query": "What should a knee replacement patient avoid?",
  "audience": "patient"
}
```

## Test

```bash
pip install pytest httpx
pytest
```

The tests run offline on the rule-based path: triage flows, warning signs, patient isolation, retrieval and upload limits. The model-backed path is not tested automatically. CI runs them with a lint check.

## Limitations

- Keyword rules miss symptoms phrased in unexpected ways, and they have not been clinically validated
- There is no authentication or access control
- Pending cases and follow-up state are held in memory. On serverless hosting they can disappear between requests

- This is triage support only and not a substitute for professional medical advice
- Direct cloud LLM calls depend on valid credentials and working network access
- Blank or scanned PDFs require OCR, which is not enabled
- RAG answers are grounded support summaries and not diagnosis or prescriptions

## Disclaimer

This system provides triage support and recovery follow-up assistance only. It is not a substitute for professional medical advice, diagnosis, or treatment.

## License

[MIT](LICENSE)
