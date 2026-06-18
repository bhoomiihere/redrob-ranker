# RecruitIQ — Intelligent Candidate Ranking System v2

> **Redrob Data & AI Challenge submission** — Hybrid TF-IDF Semantic + Multi-Signal Rule Engine

## Architecture

```
candidates.jsonl
       │
       ▼
┌──────────────────────────────────────────────────────────┐
│                    rank.py  (pipeline)                    │
│                                                           │
│  Stage 1 — TF-IDF Semantic Scoring (18% weight)          │
│    • JD text expanded with domain synonyms               │
│    • Skill repetition by proficiency + endorsements      │
│    • Unigram TF-IDF, 3000 features, sublinear TF         │
│    • Catches depth beyond exact keyword lists            │
│                                                           │
│  Stage 2 — Rule-Based Multi-Signal Scoring (82%)         │
│    ├── Skill Scorer (proficiency × duration × endorse)   │
│    ├── Career Scorer (title tier, consulting penalty,    │
│    │    product ratio, AI depth, production signals)     │
│    ├── Experience Scorer (5-9yr preferred band)          │
│    ├── Education Scorer (tier + field relevance)         │
│    ├── Behavioral Scorer (11 engagement dimensions)      │
│    │    Ghost filter: 0.05 response rate → near-zero     │
│    └── Logistics Scorer (location, work mode, salary)    │
│                                                           │
│  Stage 3 — Disqualification Multipliers                  │
│    • Consulting-only career → 0.50×                      │
│    • Wrong title domain → 0.20×                          │
│    • Research-only, no production → 0.70×                │
│                                                           │
│  Stage 4 — Sort, tie-break by ID, take top 100           │
└──────────────────────────────────────────────────────────┘
       │
       ▼
 submission.csv  (top 100, validated)
```

## Quick Start

```bash
pip install numpy scikit-learn
python rank.py --candidates ./candidates.jsonl --out ./submission.csv
```

**Runtime**: ~2 minutes on CPU | **Memory**: ~1 GB | **GPU**: not required

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| TF-IDF semantic layer | Catches "built HNSW index" even if "faiss" not listed as skill |
| Response rate as 7% weight | Ghost candidates (< 20% RR) are effectively unavailable |
| Proficiency trust multiplier | `beginner` skill = 0.3×, stops keyword stuffers |
| Consulting-only penalty | Explicit "do not want" in the JD |
| Skill duration bonus | 36+ months = full credit, < 6 months = partial |
| Endorsements bonus | Peer validation adds 0–0.1× per skill |

## Files

| File | Description |
|------|-------------|
| `rank.py` | Full pipeline — TF-IDF + rule engine |
| `submission.csv` | Ranked top-100 output |
| `submission_metadata.yaml` | Team + compute metadata |
| `requirements.txt` | numpy + scikit-learn |

## Reproduce

```bash
git clone https://github.com/YOUR_USERNAME/redrob-ranker
cd redrob-ranker
pip install -r requirements.txt
python rank.py --candidates /path/to/candidates.jsonl --out submission.csv
python validate_submission.py submission.csv
# → Submission is valid.
```
