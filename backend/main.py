"""
FastAPI backend for TalentLens AI (VIBE CODE 1.0).
Combines PyMuPDF PDF extraction, scikit-learn TF-IDF NLP scoring,
and Google Gemini API semantic evaluation with automatic fallback.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

try:
    from .nlp_engine import analyze_with_nlp, clamp
    from .parser import extract_resume_from_bytes, infer_candidate_name
except ImportError:
    from nlp_engine import analyze_with_nlp, clamp
    from parser import extract_resume_from_bytes, infer_candidate_name

load_dotenv()

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

app = FastAPI(
    title="TalentLens AI — Resume Screening API",
    version="1.0.0",
    description="NLP + PyMuPDF + Gemini API resume screening backend for VIBE CODE 1.0.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class GeminiScreeningSchema(BaseModel):
    """Structured JSON schema enforced on Gemini API responses."""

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


def _get_gemini_client() -> Optional[genai.Client]:
    """Return an initialized google-genai client if GEMINI_API_KEY is configured."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_key_here":
        return None
    return genai.Client(api_key=api_key)


def _analyze_with_gemini(
    client: genai.Client,
    candidate_name: str,
    resume_text: str,
    jd_title: str,
    jd_text: str,
    priority_skills: list[str],
    weights: dict[str, int],
) -> dict[str, Any]:
    """Run semantic candidate evaluation using the official google-genai SDK."""
    t0 = time.perf_counter()
    system_prompt = (
        "You are an unbiased, expert technical recruiter and HR-Tech NLP engine. "
        "Evaluate the candidate's resume strictly against the provided Job Description and Priority Skills. "
        "Be fair, evidence-based, and concise. Return ONLY valid JSON matching the requested schema."
    )

    user_prompt = f"""JOB TITLE: {jd_title}
PRIORITY SKILLS: {', '.join(priority_skills) if priority_skills else 'Extract from JD'}
SCORING WEIGHTS: Skills {weights.get('skills', 60)}%, Experience & Role Fit {weights.get('exp', 40)}%

JOB DESCRIPTION:
{jd_text}

CANDIDATE RESUME ({candidate_name}):
{resume_text[:8000]}

Instructions:
1. Compute integer scores (0-100) for skillsScore, experienceScore, roleAlignmentScore, and weighted overallScore.
2. List matchedSkills (skills from JD/priority found in resume), missingSkills (required skills absent), and bonusSkills (valuable extra technical skills).
3. Estimate yearsExperience (string, e.g., "3.5 yrs" or "1 yr").
4. Write a concise 2-3 sentence executiveSummary for a human reviewer.
5. List 2-3 keyExperiencePhrases (exact short phrases from the resume proving relevant impact) for visual highlighting.
6. Provide 3 tailored interviewQuestions targeting the candidate's gaps or verifying key claims."""

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            response_mime_type="application/json",
            response_schema=GeminiScreeningSchema,
            temperature=0.2,
        ),
    )

    raw_text = response.text
    if not raw_text:
        raise RuntimeError("Empty response from Gemini API")

    parsed = json.loads(raw_text)
    parsed["overallScore"] = clamp(parsed.get("overallScore", 0), 0, 100)
    parsed["skillsScore"] = clamp(parsed.get("skillsScore", 0), 0, 100)
    parsed["experienceScore"] = clamp(parsed.get("experienceScore", 0), 0, 100)
    parsed["roleAlignmentScore"] = clamp(parsed.get("roleAlignmentScore", 0), 0, 100)
    parsed["latencyMs"] = round((time.perf_counter() - t0) * 1000, 2)
    parsed["engine"] = f"Python FastAPI + Gemini ({GEMINI_MODEL})"
    return parsed


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    """Health check endpoint used by the frontend to auto-detect the Python backend."""
    gemini_ready = _get_gemini_client() is not None
    return {
        "status": "ok",
        "service": "TalentLens AI Backend",
        "pdfParser": "PyMuPDF (fitz)",
        "nlpEngine": "scikit-learn TF-IDF",
        "geminiConfigured": gemini_ready,
        "geminiModel": GEMINI_MODEL if gemini_ready else None,
    }


@app.post("/api/screen")
async def screen_resumes(
    jd_title: str = Form("Target Role"),
    jd_text: str = Form(...),
    priority_skills: str = Form("[]"),
    weights: str = Form('{"skills": 60, "exp": 40}'),
    use_local_nlp: bool = Form(False),
    text_resumes: str = Form("[]"),
    files: list[UploadFile] = File(default=[]),
) -> dict[str, Any]:
    """
    Parse uploaded PDF/TXT resumes with PyMuPDF, run scikit-learn TF-IDF NLP
    (and Gemini API when configured and enabled), and return ranked candidate insights.
    """
    pipeline_t0 = time.perf_counter()

    if not jd_text.strip():
        raise HTTPException(status_code=400, detail="Job description text is required.")

    try:
        parsed_skills: list[str] = json.loads(priority_skills) if priority_skills else []
    except json.JSONDecodeError:
        parsed_skills = [s.strip() for s in priority_skills.split(",") if s.strip()]

    try:
        parsed_weights: dict[str, int] = json.loads(weights) if weights else {"skills": 60, "exp": 40}
    except json.JSONDecodeError:
        parsed_weights = {"skills": 60, "exp": 40}

    try:
        inline_resumes: list[dict[str, Any]] = json.loads(text_resumes) if text_resumes else []
    except json.JSONDecodeError:
        inline_resumes = []

    candidates_to_screen: list[dict[str, Any]] = []

    # 1. Extract uploaded PDF/TXT files via PyMuPDF
    for upload in files:
        raw_bytes = await upload.read()
        if not raw_bytes:
            continue
        try:
            parsed = extract_resume_from_bytes(raw_bytes, upload.filename or "resume.pdf")
            candidates_to_screen.append({
                "id": None,
                "fileName": parsed.file_name,
                "candidateName": parsed.candidate_name,
                "text": parsed.text,
                "sourceType": parsed.source_type,
                "parseMs": parsed.parse_ms,
            })
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # 2. Include inline text resumes (e.g., Sample Candidates or pre-extracted texts)
    for item in inline_resumes:
        text = str(item.get("text", "")).strip()
        if len(text) < 20:
            continue
        file_name = str(item.get("fileName", "Candidate_Resume.txt"))
        cand_name = str(item.get("candidateName") or infer_candidate_name(text, file_name))
        candidates_to_screen.append({
            "id": item.get("id"),
            "fileName": file_name,
            "candidateName": cand_name,
            "text": text,
            "sourceType": str(item.get("sourceType", "TEXT")),
            "parseMs": 0.4,
        })

    if not candidates_to_screen:
        raise HTTPException(status_code=400, detail="No valid resumes provided for screening.")

    gemini_client = None if use_local_nlp else _get_gemini_client()
    results: list[dict[str, Any]] = []
    used_gemini = False

    for cand in candidates_to_screen:
        # Always compute deterministic TF-IDF baseline metrics
        nlp_result = analyze_with_nlp(
            resume_text=cand["text"],
            candidate_name=cand["candidateName"],
            jd_title=jd_title,
            jd_text=jd_text,
            priority_skills=parsed_skills,
            weights=parsed_weights,
        )

        final_analysis = nlp_result
        if gemini_client is not None:
            try:
                gemini_result = _analyze_with_gemini(
                    client=gemini_client,
                    candidate_name=cand["candidateName"],
                    resume_text=cand["text"],
                    jd_title=jd_title,
                    jd_text=jd_text,
                    priority_skills=parsed_skills,
                    weights=parsed_weights,
                )
                gemini_result["tfidfSimilarity"] = nlp_result["tfidfSimilarity"]
                final_analysis = gemini_result
                used_gemini = True
            except Exception:
                # Seamless fallback to deterministic scikit-learn NLP
                final_analysis = nlp_result

        results.append({
            "id": cand["id"],
            "fileName": cand["fileName"],
            "candidateName": cand["candidateName"],
            "text": cand["text"],
            "sourceType": cand["sourceType"],
            "parseMs": cand["parseMs"],
            **final_analysis,
        })

    results.sort(key=lambda r: r["overallScore"], reverse=True)
    total_ms = round((time.perf_counter() - pipeline_t0) * 1000, 2)

    return {
        "engineUsed": f"Python FastAPI + Gemini" if used_gemini else "Python FastAPI + Scikit-learn NLP",
        "totalLatencyMs": total_ms,
        "count": len(results),
        "results": results,
    }
