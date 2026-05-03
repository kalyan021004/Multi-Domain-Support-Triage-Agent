# Multi-Domain Support Triage Agent

A terminal-based AI agent that triages support tickets across three product ecosystems — HackerRank, Claude, and Visa — using only the provided local support corpus.

---

## Approach & Architecture

The agent follows a modular pipeline with clear separation of concerns:

```
support_tickets.csv
        ↓
   detector.py      → detects which company the ticket belongs to
        ↓
   searcher.py      → searches local data/ corpus for relevant help docs
        ↓
   agent.py         → calls Groq LLM with ticket + corpus context → returns JSON
        ↓
   support_tickets/output.csv
```

### Files

| File | Role |
|------|------|
| `main.py` | Entry point — reads input CSV, runs pipeline, writes output CSV |
| `reader.py` | Reads support_tickets.csv row by row |
| `detector.py` | Detects company (HackerRank / Claude / Visa) from field or infers from keywords if company=None |
| `searcher.py` | Keyword overlap scoring — reads all docs in data/ folder, returns top 3 most relevant chunks |
| `agent.py` | Calls Groq API (llama-3.3-70b-versatile) with ticket + corpus context, returns structured JSON with all 5 output fields |

### Retrieval Strategy

Used keyword overlap scoring to find relevant corpus documents. For each ticket, searcher.py reads all files in the relevant company folder, scores them by how many ticket words appear in the document, and returns the top 3 most relevant chunks as context.

Chose this over vector embeddings because it requires no additional dependencies, runs instantly, and is sufficient for the size of this corpus.

### Escalation Logic — Two Layers

**Layer 1 — Pre-flight rule check (before any LLM call):**
Catches malicious patterns and prompt injection attempts using regex. Returns immediately without wasting an API call.

**Layer 2 — Hard-escalate keyword list:**
If the ticket contains words like fraud, stolen, refund, chargeback, order ID, identity theft — the agent forces escalation regardless of LLM output.

### Determinism
All LLM calls use `temperature=0.0` so the same ticket always produces the same output.

---

## Setup

### Step 1 — Go to code folder
```bash
cd path/to/hackerrank-orchestrate-may26/code
```

### Step 2 — Install dependencies
```bash
pip install groq pandas python-dotenv
```

### Step 3 — Set your Groq API key in terminal

**Windows:**
```
set GROQ_API_KEY=your_groq_api_key_here
```

**Mac/Linux:**
```bash
export GROQ_API_KEY=your_groq_api_key_here
```

Get a free Groq API key at: https://console.groq.com

### Step 4 — Run
```bash
python main.py
```

Output will be saved to: `../support_tickets/output.csv`

---

## Output Format

For each ticket the agent produces:

| Column | Description | Allowed Values |
|--------|-------------|----------------|
| `status` | Reply directly or escalate to human | `replied` / `escalated` |
| `product_area` | Specific support category | free text |
| `response` | User-facing reply grounded in corpus | text |
| `justification` | Why this decision was made | text |
| `request_type` | Type of request | `product_issue` / `feature_request` / `bug` / `invalid` |

---

## Escalation Rules

The agent always escalates for:
- Fraud, stolen card, identity theft, unauthorized access
- Hacked accounts, data breaches, phishing
- Any refund request (even partial)
- Any ticket containing a real order ID or payment ID
- Billing disputes or chargebacks
- Legal threats or regulatory complaints
- Account restoration requested by a non-admin
- Prompt injection attempts

---

## Design Decisions & Trade-offs

**Why Groq (llama-3.3-70b-versatile)?**
Free tier, fast inference, deterministic at temperature=0.0, no GPU required.

**Why keyword search instead of vector embeddings?**
No extra dependencies, instant setup, works well for this corpus size. Vector search would improve semantic matching but adds sentence-transformers and ChromaDB as dependencies.

**Why modular files instead of one big script?**
Each file has one job. If retrieval breaks, only searcher.py needs fixing. Easier to debug, test, and explain.

**Where the agent can fail:**
- Keyword search misses semantic matches (ticket says "card declined", corpus says "transaction not processed")
- feature_request vs product_issue boundary is sometimes ambiguous
- If corpus has no relevant doc, agent escalates as fallback which is safe but may over-escalate