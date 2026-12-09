"""
FastAPI backend for Cognivue AI (VIBE CODE 1.0).
Combines Dual-Path PyMuPDF + Vision OCR PDF extraction, scikit-learn TF-IDF NLP scoring,
multi-provider AI API support (Gemini, OpenAI, Claude, Groq, OpenRouter, Mistral, Custom),
dynamic role search suggestions, AI JD Auto-Fill, and Explainable AI telemetry.
"""

from __future__ import annotations

import base64
import json
import os
import time
from typing import Any, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

try:
    from .ai_providers import (
        call_ai_json,
        call_vision_ocr,
        compute_xai_telemetry,
        generate_jd_autofill_fallback,
        generate_search_suggestions_fallback,
        get_configured_providers_summary,
        resolve_ai_credentials,
    )
    from .detecting_module import build_rejected_screening_result, detect_resume_document, sanitize_document_text
    from .nlp_engine import analyze_with_nlp, clamp, extract_education_score
    from .parser import extract_resume_from_bytes, infer_candidate_name
except ImportError:
    from ai_providers import (
        call_ai_json,
        call_vision_ocr,
        compute_xai_telemetry,
        generate_jd_autofill_fallback,
        generate_search_suggestions_fallback,
        get_configured_providers_summary,
        resolve_ai_credentials,
    )
    from detecting_module import build_rejected_screening_result, detect_resume_document, sanitize_document_text
    from nlp_engine import analyze_with_nlp, clamp, extract_education_score
    from parser import extract_resume_from_bytes, infer_candidate_name

load_dotenv()

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

app = FastAPI(
    title="Cognivue AI — Resume Screening API",
    version="2.0.0",
    description="Dual-Path PDF/Vision + Scikit-learn NLP + Multi-Provider AI API backend.",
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


def _analyze_with_ai_provider(
    candidate_name: str,
    resume_text: str,
    jd_title: str,
    jd_text: str,
    priority_skills: list[str],
    weights: dict[str, int],
    required_exp_years: float = 0.0,
    provider: Optional[str] = None,
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
    base_url: Optional[str] = None,
) -> dict[str, Any]:
    """Evaluate a candidate via any configured AI provider with unified JSON output."""
    t0 = time.perf_counter()
    system_prompt = (
        "You are an unbiased, expert technical recruiter and HR-Tech NLP engine. "
        "Evaluate the candidate's resume strictly against the provided Job Description and Priority Skills. "
        "Be fair, evidence-based, and concise. Return ONLY valid JSON matching the requested schema."
    )

    exp_target_line = f"{required_exp_years:g}+ years" if required_exp_years > 0 else "Not strictly specified (infer from JD)"
    user_prompt = f"""JOB TITLE: {jd_title}
PRIORITY SKILLS: {', '.join(priority_skills) if priority_skills else 'Extract from JD'}
REQUIRED EXPERIENCE: {exp_target_line}
SCORING WEIGHTS: Skills {weights.get('skills', 50)}%, Experience {weights.get('experience', weights.get('exp', 35))}%, Education {weights.get('education', 15)}%

JOB DESCRIPTION:
{jd_text}

CANDIDATE RESUME ({candidate_name}):
{resume_text[:8000]}

Return JSON with exact keys:
- overallScore (0-100 int)
- skillsScore (0-100 int)
- experienceScore (0-100 int)
- roleAlignmentScore (0-100 int)
- yearsExperience (string, e.g. "3.5 yrs")
- matchedSkills (array of strings)
- missingSkills (array of strings)
- bonusSkills (array of strings)
- executiveSummary (2-3 sentence string)
- keyExperiencePhrases (array of 2-3 exact short resume quotes)
- interviewQuestions (array of 3 tailored questions)"""

    parsed, engine_label = call_ai_json(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        provider=provider,
        api_key=api_key,
        model_name=model_name,
        base_url=base_url,
        response_schema=GeminiScreeningSchema,
    )

    parsed["overallScore"] = clamp(parsed.get("overallScore", 0), 0, 100)
    parsed["skillsScore"] = clamp(parsed.get("skillsScore", 0), 0, 100)
    parsed["experienceScore"] = clamp(parsed.get("experienceScore", 0), 0, 100)
    parsed["roleAlignmentScore"] = clamp(parsed.get("roleAlignmentScore", 0), 0, 100)
    parsed["latencyMs"] = round((time.perf_counter() - t0) * 1000, 2)
    parsed["engine"] = f"Python FastAPI + {engine_label}"
    return parsed


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    """Health check endpoint reporting Dual-Path OCR, NLP, and configured AI providers."""
    configured = get_configured_providers_summary()
    gemini_ready = "gemini" in configured
    return {
        "status": "ok",
        "service": "Cognivue AI Backend",
        "pdfParser": "PyMuPDF + Vision OCR (Dual-Path)",
        "nlpEngine": "scikit-learn TF-IDF",
        "dualPathOcr": True,
        "configuredProviders": configured,
        "geminiConfigured": gemini_ready,
        "geminiModel": GEMINI_MODEL if gemini_ready else None,
    }


@app.post("/api/search-suggestions")
def search_suggestions(req: SearchSuggestRequest) -> dict[str, Any]:
    """Generate live AI autocomplete role suggestions, variants, and inferred skills for any query."""
    query = req.query.strip()
    if not query:
        return {"suggestions": [], "engine": "Empty", "latencyMs": 0.0}

    prov, key, _ = resolve_ai_credentials(req.provider, req.api_key, req.base_url)
    if prov and key:
        t0 = time.perf_counter()
        try:
            sys_p = "You are a technical talent taxonomy AI. Return JSON with key 'suggestions': array of 4 objects, each with {title, domain, relatedVariants (array of 2-3 strings), inferredSkills (array of 6-8 strings), summary (1 short sentence)}."
            usr_p = f"Generate dynamic role suggestions and must-have skills for search query: '{query}'. Never restrict to generic roles—tailor deeply to the exact domain."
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
    """Draft a complete structured JD, priority skills, and calibrated weights for any role prompt."""
    role = req.role_title.strip()
    if not role:
        raise HTTPException(status_code=400, detail="Role title is required for AI Auto-Fill JD.")

    prov, key, _ = resolve_ai_credentials(req.provider, req.api_key, req.base_url)
    if prov and key:
        t0 = time.perf_counter()
        try:
            sys_p = (
                "You are an expert Staff Technical Recruiter. Given a role title/prompt, draft a realistic, structured Job Description. "
                "Return JSON with keys: jdTitle (string), jdText (string with Overview, Responsibilities bullets, Requirements bullets), "
                "prioritySkills (array of 6-8 exact technical skills), weights ({skills: int, experience: int, education: int} summing strictly to 100), domain (string)."
            )
            usr_p = f"Target Role Prompt: {role}\nAdditional Context: {req.context_hint or 'None'}"
            data, eng = call_ai_json(
                sys_p, usr_p,
                provider=req.provider, api_key=req.api_key, model_name=req.model, base_url=req.base_url,
            )
            w = data.get("weights", {})
            sk = clamp(w.get("skills", 50), 15, 80)
            ex = clamp(w.get("experience", 35), 10, 75)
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
    required_exp_years: float = Form(0.0),
    scoring_options: str = Form("{}"),
    use_local_nlp: bool = Form(False),
    text_resumes: str = Form("[]"),
    vision_resumes: str = Form("[]"),
    ai_provider: str = Form("auto"),
    ai_api_key: str = Form(""),
    ai_model: str = Form(""),
    ai_base_url: str = Form(""),
    files: list[UploadFile] = File(default=[]),
) -> dict[str, Any]:
    """
    Parse uploaded PDF/TXT resumes (Dual-Path Digital + Vision OCR), run scikit-learn TF-IDF NLP
    (and any configured AI API provider), and return ranked candidates with XAI telemetry.
    """
    pipeline_t0 = time.perf_counter()

    if not jd_text.strip():
        raise HTTPException(status_code=400, detail="Job description text is required.")

    try:
        parsed_skills: list[str] = json.loads(priority_skills) if priority_skills else []
    except json.JSONDecodeError:
        parsed_skills = [s.strip() for s in priority_skills.split(",") if s.strip()]

    try:
        parsed_weights: dict[str, int] = json.loads(weights) if weights else {"skills": 50, "exp": 50}
    except json.JSONDecodeError:
        parsed_weights = {"skills": 50, "exp": 50}

    try:
        parsed_scoring_opts: dict[str, Any] = json.loads(scoring_options) if scoring_options else {}
    except json.JSONDecodeError:
        parsed_scoring_opts = {}

    try:
        inline_resumes: list[dict[str, Any]] = json.loads(text_resumes) if text_resumes else []
    except json.JSONDecodeError:
        inline_resumes = []

    try:
        vision_items: list[dict[str, Any]] = json.loads(vision_resumes) if vision_resumes else []
    except json.JSONDecodeError:
        vision_items = []

    candidates_to_screen: list[dict[str, Any]] = []

    # 1. Extract uploaded PDF/TXT files via Dual-Path PyMuPDF + Vision OCR
    for upload in files:
        raw_bytes = await upload.read()
        if not raw_bytes:
            continue
        try:
            parsed = extract_resume_from_bytes(
                raw_bytes,
                upload.filename or "resume.pdf",
                ai_provider=ai_provider,
                ai_api_key=ai_api_key,
                ai_base_url=ai_base_url,
            )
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

    # 2. Handle browser-rendered PNG pages for scanned/Canva PDFs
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
            candidates_to_screen.append({
                "id": item.get("id"),
                "fileName": fname,
                "candidateName": str(item.get("candidateName") or infer_candidate_name(ocr_text, fname)),
                "text": ocr_text,
                "sourceType": "PDF (Vision OCR)",
                "parseMs": round((time.perf_counter() - t_ocr) * 1000, 2),
            })
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Vision OCR failed for '{fname}': {exc}") from exc

    # 3. Include inline text resumes (Samples, DOCX, TXT) through uniform sanitization
    for item in inline_resumes:
        text = sanitize_document_text(str(item.get("text", "")))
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

    prov, key, _ = (None, None, None) if use_local_nlp else resolve_ai_credentials(ai_provider, ai_api_key, ai_base_url)
    results: list[dict[str, Any]] = []
    ai_engine_name = None

    for cand in candidates_to_screen:
        clean_text = sanitize_document_text(cand["text"])
        detection = detect_resume_document(
            clean_text, jd_title=jd_title, jd_text=jd_text, file_name=cand["fileName"]
        )
        if not detection["isResume"]:
            rejected = build_rejected_screening_result(
                candidate_name=cand["candidateName"],
                jd_title=jd_title,
                detection=detection,
                engine="DetectingModule Gate (Blocked)",
            )
            results.append({
                "id": cand["id"],
                "fileName": cand["fileName"],
                "candidateName": cand["candidateName"],
                "text": clean_text,
                "sourceType": cand["sourceType"],
                "parseMs": cand["parseMs"],
                **rejected,
            })
            continue

        nlp_result = analyze_with_nlp(
            resume_text=clean_text,
            candidate_name=cand["candidateName"],
            jd_title=jd_title,
            jd_text=jd_text,
            priority_skills=parsed_skills,
            weights=parsed_weights,
            source_type=cand["sourceType"],
            required_exp_years=required_exp_years,
            scoring_options=parsed_scoring_opts,
        )

        final_analysis = nlp_result
        if prov and key:
            try:
                ai_result = _analyze_with_ai_provider(
                    candidate_name=cand["candidateName"],
                    resume_text=clean_text,
                    jd_title=jd_title,
                    jd_text=jd_text,
                    priority_skills=parsed_skills,
                    weights=parsed_weights,
                    required_exp_years=required_exp_years,
                    provider=prov,
                    api_key=key,
                    model_name=ai_model,
                    base_url=ai_base_url,
                )
                ai_result["tfidfSimilarity"] = nlp_result["tfidfSimilarity"]
                ai_result["isResume"] = True
                ai_result["detection"] = detection
                ai_result["documentStatus"] = "Verified Resume"
                edu_sc, edu_lbl = extract_education_score(clean_text)
                ai_result["educationScore"] = ai_result.get("educationScore", edu_sc)
                ai_result["educationSummary"] = edu_lbl
                ai_result.update(compute_xai_telemetry(
                    ai_result, parsed_skills, source_type=cand["sourceType"], word_count=len(clean_text.split())
                ))
                final_analysis = ai_result
                ai_engine_name = ai_result["engine"]
            except Exception:
                final_analysis = nlp_result

        results.append({
            "id": cand["id"],
            "fileName": cand["fileName"],
            "candidateName": cand["candidateName"],
            "text": clean_text,
            "sourceType": cand["sourceType"],
            "parseMs": cand["parseMs"],
            **final_analysis,
        })

    results.sort(
        key=lambda r: (
            1 if r.get("isResume", True) else 0,
            r.get("overallScore", 0),
            r.get("skillsScore", 0),
            len(r.get("matchedSkills", [])),
            r.get("experienceScore", 0),
            r.get("roleAlignmentScore", 0),
        ),
        reverse=True,
    )
    total_ms = round((time.perf_counter() - pipeline_t0) * 1000, 2)

    return {
        "engineUsed": ai_engine_name or "Python FastAPI + Scikit-learn NLP",
        "totalLatencyMs": total_ms,
        "count": len(results),
        "results": results,
    }
