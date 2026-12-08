"""
Vercel Serverless FastAPI entrypoint for Cognivue AI.
Defines a top-level `app = FastAPI(...)` instance as required by Vercel's FastAPI builder,
reusing `backend.ai_providers` for Multi-Provider AI, Vision OCR, Dynamic Search,
AI Auto-Fill JD, and Explainable AI telemetry with lightweight pypdf + pure-Python TF-IDF.
"""

from __future__ import annotations

import base64
import io
import json
import math
import os
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
from pypdf import PdfReader

from backend.ai_providers import (
    call_ai_json,
    call_vision_ocr,
    compute_xai_telemetry,
    generate_jd_autofill_fallback,
    generate_search_suggestions_fallback,
    get_configured_providers_summary,
    resolve_ai_credentials,
)

load_dotenv()

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
ROOT_DIR = Path(__file__).resolve().parent.parent

STOP_WORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "have", "has", "will", "your", "our", "using", "into", "over", "about",
    "in", "on", "to", "of", "a", "an", "as", "by", "or", "is", "be", "at",
}

KNOWN_TECH_SKILLS = [
    "Python", "JavaScript", "TypeScript", "React", "Node.js", "Next.js", "Tailwind CSS",
    "FastAPI", "Django", "Flask", "PyTorch", "TensorFlow", "Scikit-learn", "NLP", "LLMs",
    "RAG", "HuggingFace", "SQL", "PostgreSQL", "MongoDB", "Redis", "Docker", "Kubernetes",
    "AWS", "GCP", "Azure", "Terraform", "Git", "REST APIs", "GraphQL", "Power BI", "Tableau",
    "Pandas", "NumPy", "Excel", "Statistics", "Data Visualization", "Figma", "HTML", "CSS",
    "MLflow", "Java", "C++", "C", "Rust", "Go", "RTOS", "Embedded Rust", "Unreal Engine",
    "Unity", "Behavior Trees", "FHIR", "HL7", "BioBERT", "dbt", "Snowflake", "Apache Spark",
]

# Top-level FastAPI instance required by Vercel Python / FastAPI builder
app = FastAPI(
    title="Cognivue AI — Cloud Screening API",
    version="2.0.0",
    description="FastAPI + pypdf + Vision OCR + TF-IDF + Multi-Provider AI API for Cognivue AI.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class GeminiScreeningSchema(BaseModel):
    overallScore: int = Field(ge=0, le=100)
    skillsScore: int = Field(ge=0, le=100)
    experienceScore: int = Field(ge=0, le=100)
    roleAlignmentScore: int = Field(ge=0, le=100)
    yearsExperience: str
    matchedSkills: list[str]
    missingSkills: list[str]
    bonusSkills: list[str]
    executiveSummary: str
    keyExperiencePhrases: list[str]
    interviewQuestions: list[str]


class SearchSuggestRequest(BaseModel):
    query: str
    provider: Optional[str] = None
    api_key: Optional[str] = None
    model: Optional[str] = None
    base_url: Optional[str] = None


class AutofillJDRequest(BaseModel):
    role_title: str
    context_hint: Optional[str] = ""
    provider: Optional[str] = None
    api_key: Optional[str] = None
    model: Optional[str] = None
    base_url: Optional[str] = None


def _clamp(val: float | int, lo: int, hi: int) -> int:
    try:
        num = int(round(float(val)))
    except (TypeError, ValueError):
        num = lo
    return max(lo, min(hi, num))


def _infer_name(text: str, file_name: str) -> str:
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if 2 < len(line) <= 45 and re.fullmatch(r"[A-Za-z\s.'-]+", line):
            return line.title()
    return re.sub(r"[_-]+", " ", Path(file_name).stem).strip() or "Candidate"


def _extract_bytes(raw_bytes: bytes, file_name: str) -> tuple[str, str, float]:
    t0 = time.perf_counter()
    ext = Path(file_name).suffix.lower()
    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(raw_bytes))
        text = "\n\n".join((p.extract_text() or "") for p in reader.pages)
        src = "PDF (Digital Text)"
    elif ext == ".txt":
        text = raw_bytes.decode("utf-8", errors="ignore")
        src = "TXT"
    else:
        raise ValueError(f"Unsupported file type '{ext}' for '{file_name}'.")
    normalized = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(normalized) < 20:
        raise ValueError(f"Could not extract sufficient text from '{file_name}'.")
    return normalized, src, round((time.perf_counter() - t0) * 1000, 2)


def _tokenize(text: str) -> list[str]:
    words = re.sub(r"[^a-z0-9\s]", " ", text.lower()).split()
    return [w for w in words if len(w) > 2 and w not in STOP_WORDS]


def _tfidf_cosine(doc_a: str, doc_b: str) -> float:
    toks_a, toks_b = _tokenize(doc_a), _tokenize(doc_b)
    if not toks_a or not toks_b:
        return 0.0
    tf_a, tf_b = Counter(toks_a), Counter(toks_b)
    vocab = set(tf_a) | set(tf_b)
    vec_a, vec_b = {}, {}
    for term in vocab:
        df = (1 if term in tf_a else 0) + (1 if term in tf_b else 0)
        idf = math.log((1 + 2) / (1 + df)) + 1.0
        vec_a[term] = (1 + math.log(tf_a[term])) * idf if term in tf_a else 0.0
        vec_b[term] = (1 + math.log(tf_b[term])) * idf if term in tf_b else 0.0
    dot = sum(vec_a[t] * vec_b[t] for t in vocab)
    mag_a = math.sqrt(sum(v * v for v in vec_a.values()))
    mag_b = math.sqrt(sum(v * v for v in vec_b.values()))
    return dot / (mag_a * mag_b) if mag_a and mag_b else 0.0


def _skill_regex(skill: str) -> re.Pattern[str]:
    escaped = re.escape(skill.strip())
    return re.compile(rf"(?:^|[^a-zA-Z0-9]){escaped}(?:[^a-zA-Z0-9]|$)", re.IGNORECASE)


def _extract_years(text: str) -> float:
    matches = re.findall(r"(\d+(?:\.\d+)?)\+?\s*(?:years?|yrs?)", text, re.IGNORECASE)
    if matches:
        return max(float(m) for m in matches)
    ranges = re.findall(r"(20\d{2})\s*[-–—]\s*(20\d{2}|present|current)", text, re.IGNORECASE)
    if ranges:
        total = 0.0
        for s, e in ranges:
            end_yr = 2026 if e.lower() in {"present", "current"} else int(e)
            if end_yr >= int(s):
                total += max(0.5, float(end_yr - int(s)))
        if total > 0:
            return min(total, 15.0)
    return 1.0


def _extract_education(text: str) -> tuple[int, str]:
    if re.search(r"ph\.?d|doctorate", text, re.IGNORECASE):
        return 96, "Ph.D. / Doctorate"
    if re.search(r"m\.?tech|master|m\.?sc|m\.?s\.|mba", text, re.IGNORECASE):
        return 92, "Master's Degree"
    if re.search(r"b\.?tech|b\.?e\.|b\.?sc|bachelor|computer science|information technology|data science", text, re.IGNORECASE):
        stem = bool(re.search(r"computer science|information technology|data science|ai|software|engineering", text, re.IGNORECASE))
        return (88, "STEM / CS Degree") if stem else (76, "Bachelor's Degree")
    return 65, "Degree / Diploma"


def _analyze_nlp(
    resume_text: str,
    candidate_name: str,
    jd_title: str,
    jd_text: str,
    priority_skills: list[str],
    weights: dict[str, int],
    source_type: str = "TEXT",
) -> dict[str, Any]:
    t0 = time.perf_counter()
    jd_combined = f"{jd_title} {jd_text}".lower()
    target_skills = (
        [s.strip() for s in priority_skills if s.strip()]
        if priority_skills
        else [s for s in KNOWN_TECH_SKILLS if s.lower() in jd_combined]
    )
    matched = [s for s in target_skills if _skill_regex(s).search(resume_text)]
    missing = [s for s in target_skills if s not in matched]
    target_lower = {s.lower() for s in target_skills}
    bonus = [
        s for s in KNOWN_TECH_SKILLS
        if s.lower() not in target_lower and _skill_regex(s).search(resume_text)
    ][:6]

    skills_score = round((len(matched) / len(target_skills)) * 100) if target_skills else 65
    yrs = _extract_years(resume_text)
    yrs_fmt = int(yrs) if yrs.is_integer() else round(yrs, 1)
    years_exp = f"{yrs_fmt} yr{'' if yrs_fmt == 1 else 's'}"
    exp_score = _clamp(50 + min(yrs, 5.0) * 10, 40, 98)

    sim = _tfidf_cosine(f"{jd_title}\n{jd_text}", resume_text)
    align_score = _clamp(sim * 185, 35, 96)
    edu_score, edu_label = _extract_education(resume_text)

    sw = float(weights.get("skills", 50)) / 100.0
    if "experience" in weights and "education" in weights:
        ew = float(weights.get("experience", 35)) / 100.0
        edw = float(weights.get("education", 15)) / 100.0
    else:
        ew = float(weights.get("exp", 40)) / 100.0
        edw = 0.0

    overall = _clamp((skills_score * sw) + (((exp_score + align_score) * 0.5) * ew) + (edu_score * edw), 15, 99)

    impact_re = re.compile(
        r"\d+%|\d+k|\d+M|improved|built|architected|developed|designed|automated",
        re.IGNORECASE,
    )
    phrases = []
    for line in resume_text.splitlines():
        clean = re.sub(r"^[-•*]\s*", "", line.strip())
        if len(clean) > 25 and impact_re.search(clean):
            phrases.append(clean[:95])
        if len(phrases) >= 3:
            break

    gap_msg = (
        f"Key areas to probe during human review include {', '.join(missing[:3])}."
        if missing else "Strong technical alignment across all core requirements."
    )
    summary = (
        f"{candidate_name} demonstrates {years_exp} of relevant experience and matches "
        f"{len(matched)} of {len(target_skills)} priority skills for {jd_title}. {gap_msg}"
    )
    questions = [
        (f"Your resume doesn't mention {missing[0]}. Have you worked with it or an equivalent tool in production?"
         if missing else f"Walk us through the most complex {matched[0] if matched else 'technical'} system you've architected."),
        "Can you quantify the measurable impact of your recent project work and how you validated results?",
        (f"How would you approach ramping up on {missing[1]} within your first 30 days?"
         if len(missing) > 1 else "How do you handle debugging, testing, and code reviews in fast-paced engineering teams?"),
    ]

    base = {
        "overallScore": overall,
        "skillsScore": _clamp(skills_score, 0, 100),
        "experienceScore": exp_score,
        "roleAlignmentScore": align_score,
        "educationScore": edu_score,
        "educationSummary": edu_label,
        "yearsExperience": years_exp,
        "matchedSkills": matched,
        "missingSkills": missing,
        "bonusSkills": bonus,
        "executiveSummary": summary,
        "keyExperiencePhrases": phrases,
        "interviewQuestions": questions,
        "tfidfSimilarity": round(sim, 4),
        "latencyMs": round((time.perf_counter() - t0) * 1000, 2),
        "engine": "Python FastAPI (Cloud TF-IDF)",
    }
    base.update(compute_xai_telemetry(base, target_skills, source_type=source_type, word_count=len(resume_text.split())))
    return base


@app.get("/", include_in_schema=False)
def serve_frontend():
    for candidate in (ROOT_DIR / "public" / "index.html", ROOT_DIR / "index.html"):
        if candidate.exists():
            return FileResponse(candidate)
    return JSONResponse({"status": "ok", "service": "Cognivue AI API"})


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    configured = get_configured_providers_summary()
    gemini_ready = "gemini" in configured
    return {
        "status": "ok",
        "service": "Cognivue AI Cloud API",
        "pdfParser": "pypdf + Vision OCR (Dual-Path)",
        "nlpEngine": "Python TF-IDF Cosine",
        "dualPathOcr": True,
        "configuredProviders": configured,
        "geminiConfigured": gemini_ready,
        "geminiModel": GEMINI_MODEL if gemini_ready else None,
    }


@app.post("/api/search-suggestions")
def search_suggestions(req: SearchSuggestRequest) -> dict[str, Any]:
    query = req.query.strip()
    if not query:
        return {"suggestions": [], "engine": "Empty", "latencyMs": 0.0}

    prov, key, _ = resolve_ai_credentials(req.provider, req.api_key, req.base_url)
    if prov and key:
        t0 = time.perf_counter()
        try:
            sys_p = "You are a technical talent taxonomy AI. Return JSON with key 'suggestions': array of 4 objects, each with {title, domain, relatedVariants (2-3 strings), inferredSkills (6-8 strings), summary}."
            usr_p = f"Generate dynamic role suggestions and must-have skills for search query: '{query}'."
            data, eng = call_ai_json(
                sys_p, usr_p,
                provider=req.provider, api_key=req.api_key, model_name=req.model, base_url=req.base_url,
            )
            if isinstance(data.get("suggestions"), list) and data["suggestions"]:
                return {
                    "suggestions": data["suggestions"][:5],
                    "engine": eng,
                    "latencyMs": round((time.perf_counter() - t0) * 1000, 2),
                }
        except Exception:
            pass

    return generate_search_suggestions_fallback(query)


@app.post("/api/autofill-jd")
def autofill_jd(req: AutofillJDRequest) -> dict[str, Any]:
    role = req.role_title.strip()
    if not role:
        raise HTTPException(status_code=400, detail="Role title is required.")

    prov, key, _ = resolve_ai_credentials(req.provider, req.api_key, req.base_url)
    if prov and key:
        t0 = time.perf_counter()
        try:
            sys_p = (
                "You are a Staff Technical Recruiter. Draft a structured Job Description for the given role prompt. "
                "Return JSON: {jdTitle, jdText, prioritySkills (6-8 strings), weights: {skills, experience, education} summing to 100, domain}."
            )
            usr_p = f"Target Role Prompt: {role}\nContext: {req.context_hint or 'None'}"
            data, eng = call_ai_json(
                sys_p, usr_p,
                provider=req.provider, api_key=req.api_key, model_name=req.model, base_url=req.base_url,
            )
            w = data.get("weights", {})
            sk = _clamp(w.get("skills", 50), 15, 80)
            ex = _clamp(w.get("experience", 35), 10, 75)
            ed = max(0, min(50, 100 - sk - ex))
            if sk + ex + ed != 100:
                ex = 100 - sk - ed
            data["weights"] = {"skills": sk, "experience": ex, "education": ed, "exp": ex + ed}
            data["engine"] = eng
            data["latencyMs"] = round((time.perf_counter() - t0) * 1000, 2)
            return data
        except Exception:
            pass

    return generate_jd_autofill_fallback(role, req.context_hint or "")


@app.post("/api/screen")
async def screen_resumes(
    jd_title: str = Form("Target Role"),
    jd_text: str = Form(...),
    priority_skills: str = Form("[]"),
    weights: str = Form('{"skills": 50, "experience": 35, "education": 15, "exp": 50}'),
    use_local_nlp: bool = Form(False),
    text_resumes: str = Form("[]"),
    vision_resumes: str = Form("[]"),
    ai_provider: str = Form("auto"),
    ai_api_key: str = Form(""),
    ai_model: str = Form(""),
    ai_base_url: str = Form(""),
    files: list[UploadFile] = File(default=[]),
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if not jd_text.strip():
        raise HTTPException(status_code=400, detail="Job description text is required.")

    parsed_skills = json.loads(priority_skills) if priority_skills else []
    parsed_weights = json.loads(weights) if weights else {"skills": 50, "exp": 50}
    inline_resumes = json.loads(text_resumes) if text_resumes else []
    vision_items = json.loads(vision_resumes) if vision_resumes else []

    candidates: list[dict[str, Any]] = []
    for upload in files:
        raw = await upload.read()
        if not raw:
            continue
        try:
            text, src, parse_ms = _extract_bytes(raw, upload.filename or "resume.pdf")
            candidates.append({
                "id": None,
                "fileName": upload.filename or "resume.pdf",
                "candidateName": _infer_name(text, upload.filename or "resume.pdf"),
                "text": text,
                "sourceType": src,
                "parseMs": parse_ms,
            })
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    for item in vision_items:
        pages_b64 = item.get("pagesBase64") or []
        fname = str(item.get("fileName", "Scanned_Resume.pdf"))
        png_bytes = [
            base64.b64decode(p.split(",", 1)[-1])
            for p in pages_b64 if isinstance(p, str) and p
        ]
        if not png_bytes:
            continue
        t_ocr = time.perf_counter()
        try:
            ocr_text, _ = call_vision_ocr(
                png_bytes, fname, provider=ai_provider, api_key=ai_api_key, base_url=ai_base_url
            )
            candidates.append({
                "id": item.get("id"),
                "fileName": fname,
                "candidateName": str(item.get("candidateName") or _infer_name(ocr_text, fname)),
                "text": ocr_text,
                "sourceType": "PDF (Vision OCR)",
                "parseMs": round((time.perf_counter() - t_ocr) * 1000, 2),
            })
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Vision OCR failed for '{fname}': {exc}") from exc

    for item in inline_resumes:
        text = str(item.get("text", "")).strip()
        if len(text) < 20:
            continue
        fname = str(item.get("fileName", "Candidate_Resume.txt"))
        candidates.append({
            "id": item.get("id"),
            "fileName": fname,
            "candidateName": str(item.get("candidateName") or _infer_name(text, fname)),
            "text": text,
            "sourceType": str(item.get("sourceType", "TEXT")),
            "parseMs": 0.4,
        })

    if not candidates:
        raise HTTPException(status_code=400, detail="No valid resumes provided.")

    prov, key, _ = (None, None, None) if use_local_nlp else resolve_ai_credentials(ai_provider, ai_api_key, ai_base_url)
    results = []
    ai_engine_name = None

    for cand in candidates:
        nlp_res = _analyze_nlp(
            cand["text"], cand["candidateName"], jd_title, jd_text, parsed_skills, parsed_weights, cand["sourceType"]
        )
        final = nlp_res
        if prov and key:
            try:
                g_t0 = time.perf_counter()
                sys_p = "Unbiased technical recruiter. Return ONLY valid JSON."
                usr_p = (
                    f"JOB TITLE: {jd_title}\nPRIORITY SKILLS: {', '.join(parsed_skills)}\n"
                    f"WEIGHTS: Skills {parsed_weights.get('skills', 50)}%, Experience {parsed_weights.get('experience', 35)}%, Education {parsed_weights.get('education', 15)}%\n\n"
                    f"JOB DESCRIPTION:\n{jd_text}\n\nRESUME ({cand['candidateName']}):\n{cand['text'][:8000]}\n\n"
                    "Return JSON keys: overallScore, skillsScore, experienceScore, roleAlignmentScore, yearsExperience, "
                    "matchedSkills, missingSkills, bonusSkills, executiveSummary, keyExperiencePhrases, interviewQuestions."
                )
                parsed, eng = call_ai_json(
                    sys_p, usr_p,
                    provider=prov, api_key=key, model_name=ai_model, base_url=ai_base_url,
                    response_schema=GeminiScreeningSchema,
                )
                parsed["overallScore"] = _clamp(parsed.get("overallScore", 0), 0, 100)
                parsed["skillsScore"] = _clamp(parsed.get("skillsScore", 0), 0, 100)
                parsed["experienceScore"] = _clamp(parsed.get("experienceScore", 0), 0, 100)
                parsed["roleAlignmentScore"] = _clamp(parsed.get("roleAlignmentScore", 0), 0, 100)
                parsed["tfidfSimilarity"] = nlp_res["tfidfSimilarity"]
                edu_sc, edu_lbl = _extract_education(cand["text"])
                parsed["educationScore"] = parsed.get("educationScore", edu_sc)
                parsed["educationSummary"] = edu_lbl
                parsed["latencyMs"] = round((time.perf_counter() - g_t0) * 1000, 2)
                parsed["engine"] = f"Python FastAPI + {eng}"
                parsed.update(compute_xai_telemetry(parsed, parsed_skills, source_type=cand["sourceType"], word_count=len(cand["text"].split())))
                final = parsed
                ai_engine_name = parsed["engine"]
            except Exception:
                final = nlp_res

        results.append({
            "id": cand["id"],
            "fileName": cand["fileName"],
            "candidateName": cand["candidateName"],
            "text": cand["text"],
            "sourceType": cand["sourceType"],
            "parseMs": cand["parseMs"],
            **final,
        })

    results.sort(key=lambda r: r["overallScore"], reverse=True)
    return {
        "engineUsed": ai_engine_name or "Python FastAPI + Cloud TF-IDF",
        "totalLatencyMs": round((time.perf_counter() - t0) * 1000, 2),
        "count": len(results),
        "results": results,
    }
