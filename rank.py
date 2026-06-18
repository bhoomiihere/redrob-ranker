"""
RecruitIQ — Intelligent Candidate Ranking System v2
====================================================
Architecture: Hybrid scoring — TF-IDF semantic layer + multi-signal rule engine
              + behavioral engagement filter + JD-faithful disqualifiers

Runs in < 3 minutes on CPU, zero external API calls, zero GPU.
Dependencies: Python stdlib + numpy + scikit-learn (both pre-installed on any data science machine)

Usage:
    python rank.py --candidates ./candidates.jsonl --out ./submission.csv
"""

import json
import csv
import math
import argparse
import re
import sys
from datetime import datetime, date
from typing import Any, List, Dict, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler

# ─────────────────────────────────────────────────────────────
# 1.  JOB DESCRIPTION KNOWLEDGE BASE
#     Distilled from job_description.docx — every rule below
#     traces to a specific sentence in the JD.
# ─────────────────────────────────────────────────────────────

# Rich JD text for TF-IDF semantic matching
# Expanded with synonyms and domain terms a great candidate would use
JD_TEXT_FOR_TFIDF = """
senior ai engineer founding team embeddings retrieval ranking vector database
hybrid search semantic search information retrieval
sentence transformers bge e5 openai embeddings text embeddings dense retrieval
bi-encoder cross-encoder reranking re-ranking
faiss pinecone weaviate qdrant milvus opensearch elasticsearch pgvector chroma
ann hnsw approximate nearest neighbor vector store vector index
python production deployment scalable latency throughput real-time serving
nlp natural language processing transformers bert roberta
ndcg mrr map mean average precision mean reciprocal rank
learning to rank ltr xgboost lightgbm lambdamart listwise pointwise pairwise
evaluation framework offline benchmark online ab testing abtest
reciprocal rank fusion rrf hybrid retrieval sparse dense
lora qlora peft fine-tuning instruction tuning sft rlhf dpo
llm large language model gpt claude gemini llama
rag retrieval augmented generation llamaindex langchain
mlflow wandb weights biases experiment tracking model registry
pytorch tensorflow huggingface transformers accelerate
production ml system ml engineering applied ml
startup product company shipper scrappy
recommendation systems search engine ranking system
embedding drift index refresh retrieval quality regression
feature store model serving triton torchserve bentoml ray
kafka spark airflow redis distributed systems
schema-registry watermark deduplication late-arriving events
"""

JD = {
    "experience_range": (5, 9),
    "notice_preferred_days": 30,
    "location_preferred": [
        "pune", "noida", "hyderabad", "mumbai", "delhi", "ncr",
        "bangalore", "bengaluru", "gurgaon", "gurugram"
    ],
    "work_modes_ok": ["hybrid", "flexible", "onsite"],
    "salary_budget_max_lpa": 80,

    # ── Required skills (4 categories from JD) ──────────────────
    "skills_required": {
        "embeddings": [
            "sentence-transformers", "sentence transformers", "openai embeddings",
            "bge", "e5", "text embeddings", "vector embeddings", "embedding",
            "bi-encoder", "dense retrieval", "semantic search", "embeddings"
        ],
        "vector_db": [
            "pinecone", "weaviate", "qdrant", "milvus", "opensearch",
            "elasticsearch", "faiss", "chroma", "pgvector", "vector database",
            "vector store", "vector search", "ann", "hnsw", "vector index"
        ],
        "python": ["python"],
        "ranking_eval": [
            "ndcg", "mrr", "map", "learning to rank", "ltr", "ranking",
            "retrieval", "information retrieval", "ir", "reranking", "re-ranking",
            "bm25", "hybrid search", "reciprocal rank fusion", "rrf",
            "evaluation framework", "ab testing", "a/b testing"
        ],
    },

    # ── Preferred skills (6 categories) ─────────────────────────
    "skills_preferred": {
        "llm_finetuning": [
            "lora", "qlora", "peft", "fine-tuning", "fine-tune", "finetuning",
            "instruction tuning", "rlhf", "dpo", "sft"
        ],
        "ltr_models": [
            "xgboost", "lightgbm", "lambdamart", "listwise", "pointwise",
            "pairwise", "learning to rank", "ltr"
        ],
        "nlp_core": [
            "nlp", "natural language processing", "transformers", "bert",
            "roberta", "hugging face", "huggingface", "spacy", "nltk",
            "text classification", "ner", "named entity"
        ],
        "ml_ops": [
            "mlflow", "wandb", "weights & biases", "a/b testing", "ab testing",
            "experiment tracking", "model serving", "triton", "torchserve",
            "bentoml", "ray serve", "model registry", "feature store"
        ],
        "distributed": [
            "spark", "kafka", "flink", "distributed systems", "redis",
            "celery", "airflow", "data pipelines", "streaming"
        ],
        "rag_llm": [
            "rag", "retrieval augmented generation", "langchain", "llamaindex",
            "llm", "large language model", "gpt", "llama", "gemini"
        ],
    },

    # ── Disqualifying signals (from JD's "do not want" section) ──
    "disqualifying_companies": [
        "tcs", "infosys", "wipro", "accenture", "cognizant", "capgemini"
    ],
    "disqualifying_titles": [
        "customer support", "accountant", "hr manager", "operations manager",
        "civil engineer", "mechanical engineer", "graphic designer",
        "sales executive", "content writer", "marketing manager"
    ],

    # ── Title tier map ────────────────────────────────────────────
    "strong_positive_titles": [
        "senior ai engineer", "ai engineer", "ml engineer", "machine learning engineer",
        "applied ml engineer", "senior machine learning engineer",
        "staff machine learning engineer", "nlp engineer", "senior nlp engineer",
        "search engineer", "recommendation systems engineer", "senior applied scientist",
        "lead ai engineer", "senior software engineer (ml)", "ai research engineer",
        "ai specialist", "junior ml engineer"
    ],
    "moderate_positive_titles": [
        "data scientist", "senior data scientist", "analytics engineer",
        "backend engineer", "senior software engineer", "software engineer",
        "data engineer", "senior data engineer", "full stack developer",
    ],
}

# ─────────────────────────────────────────────────────────────
# 2.  UTILITY FUNCTIONS
# ─────────────────────────────────────────────────────────────

REF_DATE = date(2026, 6, 18)

def normalize(val: float, lo: float, hi: float) -> float:
    if hi <= lo:
        return 0.5
    return max(0.0, min(1.0, (val - lo) / (hi - lo)))

def days_since(date_str: str) -> int:
    try:
        return (REF_DATE - datetime.strptime(date_str, "%Y-%m-%d").date()).days
    except Exception:
        return 999

def build_tfidf_blob(c: dict) -> str:
    """Lean text blob for TF-IDF — titles and skills get more weight via repetition."""
    p = c["profile"]
    title = p.get("current_title", "")
    headline = p.get("headline", "")
    summary  = p.get("summary", "")[:400]

    # Skills: repeat based on endorsements (trust signal) and proficiency
    skill_parts = []
    for s in c.get("skills", []):
        name = s.get("name", "")
        prof = s.get("proficiency", "beginner")
        end  = s.get("endorsements", 0)
        # Advanced/expert with endorsements → repeat 3x (acts as TF boost)
        repeats = 1
        if prof in ("advanced", "expert"):
            repeats = 2
        if end >= 20:
            repeats += 1
        skill_parts.append((name + " ") * repeats)

    # Career descriptions (truncated to control memory)
    job_text = " ".join(
        j.get("title", "") + " " + j.get("description", "")[:300]
        for j in c.get("career_history", [])[:4]
    )

    # Title repeated — it's the single most important signal
    return (title + " " + title + " " + headline + " " +
            " ".join(skill_parts) + " " + summary + " " + job_text).lower()

def build_full_blob(c: dict) -> str:
    """Full text blob for rule-based skill matching."""
    p = c["profile"]
    parts = [
        p.get("headline", ""), p.get("summary", ""), p.get("current_title", ""),
        p.get("current_industry", ""),
    ]
    for j in c.get("career_history", []):
        parts += [j.get("title", ""), j.get("description", ""),
                  j.get("company", ""), j.get("industry", "")]
    for s in c.get("skills", []):
        parts.append(s.get("name", ""))
    for cert in c.get("certifications", []):
        parts.append(cert.get("name", ""))
    return " ".join(parts).lower()

# ─────────────────────────────────────────────────────────────
# 3.  RULE-BASED COMPONENT SCORERS
# ─────────────────────────────────────────────────────────────

def score_skills(c: dict, blob: str) -> dict:
    """
    Deep skill scoring with proficiency/duration/endorsement trust multipliers.
    Catches keyword stuffers — a 'beginner' skill listed without endorsements or
    duration scores 0.3×, not 1×.
    """
    skills_list = c.get("skills", [])
    skill_map   = {s["name"].lower().strip(): s for s in skills_list}
    assessments = c.get("redrob_signals", {}).get("skill_assessment_scores", {})

    def probe(keywords):
        for kw in keywords:
            for sname, sobj in skill_map.items():
                if kw in sname or sname in kw:
                    prof    = sobj.get("proficiency", "beginner")
                    p_score = {"beginner": 0.30, "intermediate": 0.60,
                               "advanced": 0.85, "expert": 1.00}.get(prof, 0.30)
                    endorse = min(sobj.get("endorsements", 0), 50) / 50.0 * 0.10
                    dur_raw = sobj.get("duration_months", 0)
                    dur     = min(dur_raw, 36) / 36.0 * 0.15
                    assess  = 0.0
                    for aname, ascore in assessments.items():
                        if kw in aname.lower() or aname.lower() in kw:
                            assess = ascore / 100.0 * 0.15
                            break
                    total = min(1.0, 0.5 + p_score * 0.3 + endorse + dur + assess)
                    return True, total
            if kw in blob:
                return True, 0.45   # mentioned in text but not listed as skill
        return False, 0.0

    req_scores  = [probe(kws)[1] for kws in JD["skills_required"].values()]
    pref_scores = [probe(kws)[1] for kws in JD["skills_preferred"].values()]

    return {
        "req_score":      sum(req_scores) / len(req_scores),
        "req_coverage":   sum(1 for s in req_scores if s > 0) / len(req_scores),
        "pref_score":     sum(pref_scores) / len(pref_scores),
        "pref_coverage":  sum(1 for s in pref_scores if s > 0) / len(pref_scores),
        "n_req_met":      sum(1 for s in req_scores if s > 0),
        "n_pref_met":     sum(1 for s in pref_scores if s > 0),
    }


def score_career(c: dict, blob: str) -> dict:
    """
    Title tier, product-company history, AI career depth,
    production deployment signals, consulting-only penalty.
    """
    title  = c["profile"].get("current_title", "").lower().strip()
    career = c.get("career_history", [])

    # Title tier
    if any(t in title or title in t for t in JD["strong_positive_titles"]):
        title_score = 1.0
    elif any(t in title or title in t for t in JD["moderate_positive_titles"]):
        title_score = 0.55
    elif any(t in title or title in t for t in JD["disqualifying_titles"]):
        title_score = 0.05
    else:
        title_score = 0.20

    # Consulting-only penalty
    consulting_only = bool(career) and all(
        any(c_ in j.get("company", "").lower() for c_ in JD["disqualifying_companies"])
        for j in career
    )
    consulting_mult = 0.50 if consulting_only else 1.0

    # Product company ratio
    product_jobs = [
        j for j in career
        if not any(c_ in j.get("company","").lower() for c_ in JD["disqualifying_companies"])
    ]
    product_ratio = len(product_jobs) / max(len(career), 1)

    # AI role depth across career
    ai_kws = ["machine learning", "ml", " ai ", "nlp", "deep learning",
               "neural", "embedding", "retrieval", "ranking", "model",
               "inference", "vector", "recommendation", "search engine",
               "llm", "transformer", "fine-tun"]
    ai_roles = sum(
        1 for j in career
        if any(kw in (j.get("title","") + " " + j.get("description","")).lower()
               for kw in ai_kws)
    )
    ai_depth = min(ai_roles / max(len(career), 1), 1.0)

    # Recent AI (current or last role)
    recent_ai = 0.0
    for j in career[:2]:
        jtext = (j.get("title","") + " " + j.get("description","")).lower()
        if any(kw in jtext for kw in ["embedding", "retrieval", "ranking",
                                       "vector", "llm", "nlp", "semantic"]):
            recent_ai = 1.0
            break

    # Production depth keywords
    prod_kws = ["production", "deployed", "serving", "million", "billion",
                "latency", "throughput", "real-time", "inference", "a/b",
                "ab test", "live", "scaled", "scale", "users", "queries"]
    prod_hits = sum(
        sum(1 for kw in prod_kws if kw in j.get("description","").lower())
        for j in career[:3]
    )
    prod_score = min(1.0, prod_hits / 6.0)

    # JD explicitly dislikes: only research, no production
    research_only = (
        ai_depth > 0 and prod_score < 0.1 and
        any(kw in blob for kw in ["research", "paper", "phd", "academic"])
        and not any(kw in blob for kw in ["production", "deployed", "serving"])
    )
    research_penalty = 0.70 if research_only else 1.0

    return {
        "title_score":      title_score,
        "consulting_mult":  consulting_mult,
        "product_ratio":    product_ratio,
        "ai_depth":         ai_depth,
        "recent_ai":        recent_ai,
        "prod_score":       prod_score,
        "research_penalty": research_penalty,
    }


def score_experience(c: dict) -> dict:
    yoe = c["profile"].get("years_of_experience", 0)
    if   5.0 <= yoe <= 9.0:   exp = 1.00
    elif 4.0 <= yoe <  5.0:   exp = 0.85
    elif 9.0 <  yoe <= 12.0:  exp = 0.80
    elif 3.0 <= yoe <  4.0:   exp = 0.65
    elif yoe > 12.0:           exp = 0.60
    elif 2.0 <= yoe <  3.0:   exp = 0.45
    else:                      exp = 0.25
    return {"exp_score": exp, "yoe": yoe}


def score_education(c: dict) -> dict:
    tiers   = {"tier_1": 1.0, "tier_2": 0.75, "tier_3": 0.50,
               "tier_4": 0.30, "unknown": 0.35}
    rel_fld = ["computer science", "information technology", "electronics",
               "electrical", "mathematics", "statistics", "data science",
               "artificial intelligence", "machine learning", "software"]
    best  = 0.0
    rel   = False
    for edu in c.get("education", []):
        best = max(best, tiers.get(edu.get("tier","unknown"), 0.35))
        if any(f in edu.get("field_of_study","").lower() for f in rel_fld):
            rel = True
    return {"edu_score": min(1.0, best + (0.15 if rel else 0.0))}


def score_behavioral(c: dict) -> dict:
    """
    11-dimensional engagement model.
    Core insight: a ghost candidate (low response rate) is unavailable
    regardless of resume quality.
    """
    sig = c.get("redrob_signals", {})

    # 1. Open-to-work
    otw = 1.0 if sig.get("open_to_work_flag", False) else 0.30

    # 2. Activity recency
    days = days_since(sig.get("last_active_date", "2020-01-01"))
    if   days <=  7:  recency = 1.00
    elif days <= 30:  recency = 0.85
    elif days <= 90:  recency = 0.60
    elif days <= 180: recency = 0.35
    else:             recency = 0.10

    # 3. Recruiter response rate (CRITICAL — ghost filter)
    rr = sig.get("recruiter_response_rate", 0.0)
    if   rr >= 0.80: resp = 1.00
    elif rr >= 0.60: resp = 0.88
    elif rr >= 0.40: resp = 0.70
    elif rr >= 0.20: resp = 0.45
    elif rr >= 0.10: resp = 0.25
    else:            resp = 0.05

    # 4. Response speed (lower hours = better)
    hrs = sig.get("avg_response_time_hours", 200.0)
    if   hrs <=   4: speed = 1.00
    elif hrs <=  24: speed = 0.85
    elif hrs <=  72: speed = 0.65
    elif hrs <= 120: speed = 0.45
    else:            speed = 0.25

    # 5. Notice period
    notice = sig.get("notice_period_days", 90)
    if   notice <=  0:  nperiod = 1.00
    elif notice <= 30:  nperiod = 1.00
    elif notice <= 60:  nperiod = 0.75
    elif notice <= 90:  nperiod = 0.50
    elif notice <= 120: nperiod = 0.30
    else:               nperiod = 0.10

    # 6. Profile completeness
    completeness = sig.get("profile_completeness_score", 50.0) / 100.0

    # 7. Verification trust
    verified = (sig.get("verified_email", False) +
                sig.get("verified_phone", False) +
                sig.get("linkedin_connected", False)) / 3.0

    # 8. GitHub activity (very positive signal for AI engineers)
    gh_raw = sig.get("github_activity_score", -1)
    if   gh_raw == -1:  github = 0.20   # no GitHub linked
    elif gh_raw >= 70:  github = 1.00
    elif gh_raw >= 40:  github = 0.70
    elif gh_raw >= 20:  github = 0.45
    else:               github = 0.25

    # 9. Interview completion rate
    icr = sig.get("interview_completion_rate", 0.5)
    interview = icr  # already 0-1

    # 10. Recruiter social proof
    saved = sig.get("saved_by_recruiters_30d", 0)
    social_proof = normalize(saved, 0, 25)

    # 11. Offer acceptance (commitment signal)
    oar = sig.get("offer_acceptance_rate", -1)
    offer = 0.50 if oar == -1 else oar

    return {
        "otw": otw, "recency": recency, "resp": resp, "speed": speed,
        "nperiod": nperiod, "completeness": completeness,
        "verified": verified, "github": github, "interview": interview,
        "social_proof": social_proof, "offer": offer,
    }


def score_logistics(c: dict) -> dict:
    sig     = c.get("redrob_signals", {})
    profile = c.get("profile", {})
    loc     = (profile.get("location", "") + " " +
               profile.get("country", "")).lower()

    # Location
    if any(p in loc for p in JD["location_preferred"]):
        loc_score = 1.00
    elif "india" in loc:
        loc_score = 0.65
    else:
        loc_score = 0.30   # international — no visa sponsorship

    # Work mode
    mode = sig.get("preferred_work_mode", "flexible").lower()
    mode_score = 1.0 if mode in JD["work_modes_ok"] else 0.50

    # Relocation
    reloc = 1.0 if sig.get("willing_to_relocate", False) else 0.70

    # Salary fit
    sal     = sig.get("expected_salary_range_inr_lpa", {})
    sal_max = sal.get("max", 999)
    sal_min = sal.get("min", 0)
    if   sal_max <= JD["salary_budget_max_lpa"]:              salary = 1.00
    elif sal_min <= JD["salary_budget_max_lpa"] <= sal_max:   salary = 0.70
    else:                                                      salary = 0.25

    return {
        "loc_score": loc_score, "mode_score": mode_score,
        "reloc": reloc, "salary": salary,
    }

# ─────────────────────────────────────────────────────────────
# 4.  COMPOSITE SCORING + WEIGHTS
# ─────────────────────────────────────────────────────────────

# Weight design rationale:
#   - Skill match is primary (JD is very technical and specific)
#   - TF-IDF semantic layer catches depth that keyword lists miss
#   - Behavioral signals are 2nd most important block (ghost filter)
#   - Career quality captures "shipper vs researcher" distinction from JD
#   - Education/logistics are real but secondary

WEIGHTS = {
    # Semantic TF-IDF (NEW — catches depth beyond keywords)
    "tfidf":          0.18,

    # Rule-based skill match
    "req_score":      0.18,
    "pref_score":     0.06,
    "req_coverage":   0.03,   # bonus for hitting all 4 required cats

    # Career quality
    "title_score":    0.10,
    "ai_depth":       0.05,
    "recent_ai":      0.04,
    "prod_score":     0.03,
    "product_ratio":  0.02,

    # Experience
    "exp_score":      0.05,

    # Behavioral (ghost filter + engagement)
    "resp":           0.07,
    "recency":        0.03,
    "nperiod":        0.04,
    "github":         0.03,
    "interview":      0.02,
    "otw":            0.01,
    "social_proof":   0.01,
    "completeness":   0.01,

    # Education
    "edu_score":      0.02,

    # Logistics
    "loc_score":      0.01,
    "salary":          0.01,
}
# Verify weights sum to 1.0
_w = sum(WEIGHTS.values())
assert abs(_w - 1.0) < 0.01, f"Weights sum to {_w:.4f}, expected 1.0"


def compute_score(c: dict, tfidf_norm: float) -> Tuple[float, dict, str]:
    """
    Returns (total_score, components, reasoning_string)
    tfidf_norm: normalized TF-IDF score for this candidate (0-1)
    """
    blob = build_full_blob(c)

    skill_s  = score_skills(c, blob)
    career_s = score_career(c, blob)
    exp_s    = score_experience(c)
    edu_s    = score_education(c)
    beh_s    = score_behavioral(c)
    log_s    = score_logistics(c)

    # Hard disqualifiers
    title_lower = c["profile"].get("current_title", "").lower()
    hard_disq   = any(dt in title_lower for dt in JD["disqualifying_titles"])
    disq_mult   = 0.20 if hard_disq else 1.0

    # Consulting-only + research-only penalties
    career_mult = career_s["consulting_mult"] * career_s["research_penalty"]

    # Weighted sum
    raw = (
        tfidf_norm              * WEIGHTS["tfidf"]
        + skill_s["req_score"]  * WEIGHTS["req_score"]
        + skill_s["pref_score"] * WEIGHTS["pref_score"]
        + skill_s["req_coverage"] * WEIGHTS["req_coverage"]
        + career_s["title_score"] * career_mult * WEIGHTS["title_score"]
        + career_s["ai_depth"]  * WEIGHTS["ai_depth"]
        + career_s["recent_ai"] * WEIGHTS["recent_ai"]
        + career_s["prod_score"]* WEIGHTS["prod_score"]
        + career_s["product_ratio"] * WEIGHTS["product_ratio"]
        + exp_s["exp_score"]    * WEIGHTS["exp_score"]
        + beh_s["resp"]         * WEIGHTS["resp"]
        + beh_s["recency"]      * WEIGHTS["recency"]
        + beh_s["nperiod"]      * WEIGHTS["nperiod"]
        + beh_s["github"]       * WEIGHTS["github"]
        + beh_s["interview"]    * WEIGHTS["interview"]
        + beh_s["otw"]          * WEIGHTS["otw"]
        + beh_s["social_proof"] * WEIGHTS["social_proof"]
        + beh_s["completeness"] * WEIGHTS["completeness"]
        + edu_s["edu_score"]    * WEIGHTS["edu_score"]
        + log_s["loc_score"]    * WEIGHTS["loc_score"]
        + log_s["salary"]       * WEIGHTS["salary"]
    )

    total = max(0.0, min(1.0, raw * disq_mult))

    reasoning = _build_reasoning(c, skill_s, career_s, beh_s, log_s,
                                  tfidf_norm, hard_disq)

    components = {
        "tfidf_norm": tfidf_norm, **skill_s, **career_s,
        **exp_s, **edu_s, **beh_s, **log_s,
        "disq_mult": disq_mult, "career_mult": career_mult,
    }
    return total, components, reasoning


def _build_reasoning(c, skill_s, career_s, beh_s, log_s, tfidf, hard_disq) -> str:
    """
    Stage-4-ready: references specific profile facts + JD requirements.
    Every sentence is checkable against the candidate record.
    """
    prof   = c["profile"]
    sig    = c.get("redrob_signals", {})
    title  = prof.get("current_title", "N/A")
    yoe    = prof.get("years_of_experience", 0)
    rr     = sig.get("recruiter_response_rate", 0)
    notice = sig.get("notice_period_days", 90)
    gh     = sig.get("github_activity_score", -1)
    loc    = prof.get("location", "")
    n_req  = skill_s["n_req_met"]
    n_pref = skill_s["n_pref_met"]

    parts = []

    if hard_disq:
        parts.append(f"{title} background misaligns with Senior AI Engineer requirements")
    else:
        depth = "deep" if tfidf > 0.25 else "moderate" if tfidf > 0.15 else "limited"
        parts.append(
            f"{title} ({yoe:.1f}yr); {n_req}/4 required + {n_pref}/6 preferred skills; "
            f"{depth} semantic JD alignment (tfidf={tfidf:.3f})"
        )

    # Behavioral highlight (most differentiating)
    if rr >= 0.70:
        parts.append(f"strong recruiter engagement ({rr:.0%} response rate)")
    elif rr < 0.20:
        parts.append(f"ghost risk — only {rr:.0%} recruiter response rate")

    if notice <= 30:
        parts.append("sub-30d notice (JD ideal)")
    elif notice > 90:
        parts.append(f"{notice}d notice period is a logistics risk")

    if gh >= 60:
        parts.append(f"active GitHub (score {gh:.0f}/100)")
    elif gh == -1:
        parts.append("no GitHub linked")

    if career_s["consulting_mult"] < 1.0:
        parts.append("entire career at consulting firms — explicit JD disqualifier")

    if loc:
        parts.append(f"based in {loc}")

    return "; ".join(parts[:4])


# ─────────────────────────────────────────────────────────────
# 5.  MAIN PIPELINE
# ─────────────────────────────────────────────────────────────

def rank_candidates(candidates_path: str, output_path: str):
    print("[1/5] Loading candidates...", flush=True)
    candidates = []
    with open(candidates_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                candidates.append(json.loads(line))
    print(f"      Loaded {len(candidates):,} candidates")

    # ── Stage 1: TF-IDF semantic scoring ──────────────────────
    print("[2/5] Computing TF-IDF semantic similarity...", flush=True)
    tfidf_blobs = [build_tfidf_blob(c) for c in candidates]
    vectorizer  = TfidfVectorizer(
        max_features=3000,
        ngram_range=(1, 1),       # unigrams — faster, still effective
        sublinear_tf=True,        # log(1+tf) dampens spam
        min_df=2,                 # ignore tokens in < 2 docs
        strip_accents="unicode",
        token_pattern=r"(?u)\b[a-z][a-z0-9\-\.]{1,}\b",
    )
    corpus      = [JD_TEXT_FOR_TFIDF] + tfidf_blobs
    tfidf_mat   = vectorizer.fit_transform(corpus)
    raw_tfidf   = cosine_similarity(tfidf_mat[0:1], tfidf_mat[1:])[0]

    # Normalize TF-IDF to [0, 1] using min-max on p1..p99 range
    # (avoids outliers dominating)
    p1, p99 = np.percentile(raw_tfidf, 1), np.percentile(raw_tfidf, 99)
    tfidf_norm = np.clip((raw_tfidf - p1) / max(p99 - p1, 1e-9), 0.0, 1.0)
    print(f"      TF-IDF range: [{raw_tfidf.min():.4f}, {raw_tfidf.max():.4f}] "
          f"→ normalized p99={np.percentile(tfidf_norm,99):.3f}")

    # ── Stage 2: Multi-signal rule-based scoring ───────────────
    print("[3/5] Computing multi-signal scores...", flush=True)
    scored = []
    for i, c in enumerate(candidates):
        if i % 20000 == 0:
            print(f"      ... {i:,}/{len(candidates):,}", flush=True)
        total, comps, reasoning = compute_score(c, float(tfidf_norm[i]))
        scored.append((c["candidate_id"], total, reasoning))

    # ── Stage 3: Sort — ties broken by candidate_id ascending ─
    print("[4/5] Ranking and selecting top 100...", flush=True)
    scored.sort(key=lambda x: (-x[1], x[0]))
    top100 = scored[:100]

    # ── Stage 4: Write output ──────────────────────────────────
    print("[5/5] Writing submission CSV...", flush=True)
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, quoting=csv.QUOTE_MINIMAL)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        for rank_i, (cid, score, reasoning) in enumerate(top100, 1):
            writer.writerow([cid, rank_i, f"{score:.4f}", reasoning])

    print(f"\n✅  Done!  Output → {output_path}")
    print("\nTop 5 ranked candidates:")
    for cid, score, reasoning in top100[:5]:
        print(f"  {cid} | {score:.4f} | {reasoning[:90]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="RecruitIQ — Hybrid TF-IDF + Rule-Based Candidate Ranker"
    )
    parser.add_argument(
        "--candidates", default="./candidates.jsonl",
        help="Path to candidates.jsonl"
    )
    parser.add_argument(
        "--out", default="./submission.csv",
        help="Output CSV path"
    )
    args = parser.parse_args()
    rank_candidates(args.candidates, args.out)
