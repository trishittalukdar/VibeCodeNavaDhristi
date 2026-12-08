"""
Vercel Serverless FastAPI entrypoint for TalentLens AI.
Uses backend.main when full local dependencies (PyMuPDF, scikit-learn) are installed,
and falls back to a lightweight pure-Python TF-IDF + pypdf + google-genai engine
designed to fit cleanly within Vercel's serverless bundle limits.
"""

from __future__ import annotations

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
from pydantic import BaseModel, Field

load_dotenv()

try:
    # Use full PyMuPDF + scikit-learn backend if installed
    from backend.main import app as _full_app  # type: ignore

    app = _full_app
except ImportError:
    from google import genai
    from google.genai import types
    from pypdf import PdfReader

    GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    STOP_WORDS = {
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
        "have", "has", "will", "your", "our", "using", "into", "over", "about",
        "in", "on", "to", "of", "a", "an", "as", "by", "or", "is", "be", "at",
    }
    KNOWN_TECH_SKILLS = [
        "Python", "JavaScript", "TypeScript", "React", "Node.js", "Next.js", "Tailwind CSS",
        "FastAPI", "Django", "Flask", "PyTorch", "TensorFlow", "Scikit-learn", "NLP", "LLMs",
        "RAG", "HuggingFace", "SQL", "PostgreSQL", "MongoDB", "Redis", "Docker", "Kubernetes",
        "AWS", "GCP", "Git", "REST APIs", "Power BI", "Tableau", "Pandas", "NumPy", "Excel",
        "Statistics", "Data Visualization", "Figma", "HTML", "CSS", "MLflow", "Java", "C++",
    ]

    app = FastAPI(
        title="TalentLens AI — Cloud Screening API",
        version="1.0.0",
        description="Lightweight FastAPI + pypdf + TF-IDF + Gemini API backend for Vercel.",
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
            src = "PDF (pypdf)"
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
        # Smooth IDF across the two-document pair + sublinear TF weighting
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

    def _analyze_nlp(
        resume_text: str,
        candidate_name: str,
        jd_title: str,
        jd_text: str,
        priority_skills: list[str],
        weights: dict[str, int],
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

        sw = float(weights.get("skills", 60)) / 100.0
        ew = float(weights.get("exp", 40)) / 100.0
        overall = _clamp((skills_score * sw) + (((exp_score + align_score) * 0.5) * ew), 15, 99)

        impact_re = re.compile(r"\d+%|\d+k|\d+M|improved|built|architected|developed|designed|automated", re.IGNORECASE)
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

        return {
            "overallScore": overall,
            "skillsScore": _clamp(skills_score, 0, 100),
            "experienceScore": exp_score,
            "roleAlignmentScore": align_score,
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

    def _get_gemini_client() -> Optional[genai.Client]:
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key or api_key == "your_key_here":
            return None
        return genai.Client(api_key=api_key)

    @app.get("/api/health")
    def health_check() -> dict[str, Any]:
        gemini_ready = _get_gemini_client() is not None
        return {
            "status": "ok",
            "service": "TalentLens AI Cloud API",
            "pdfParser": "pypdf (Serverless)",
            "nlpEngine": "Python TF-IDF Cosine",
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
        t0 = time.perf_counter()
        if not jd_text.strip():
            raise HTTPException(status_code=400, detail="Job description text is required.")

        parsed_skills = json.loads(priority_skills) if priority_skills else []
        parsed_weights = json.loads(weights) if weights else {"skills": 60, "exp": 40}
        inline_resumes = json.loads(text_resumes) if text_resumes else []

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

        client = None if use_local_nlp else _get_gemini_client()
        results = []
        used_gemini = False

        for cand in candidates:
            nlp_res = _analyze_nlp(
                cand["text"], cand["candidateName"], jd_title, jd_text, parsed_skills, parsed_weights
            )
            final = nlp_res
            if client is not None:
                try:
                    g_t0 = time.perf_counter()
                    prompt = (
                        f"JOB TITLE: {jd_title}\nPRIORITY SKILLS: {', '.join(parsed_skills)}\n"
                        f"WEIGHTS: Skills {parsed_weights.get('skills', 60)}%, Exp {parsed_weights.get('exp', 40)}%\n\n"
                        f"JOB DESCRIPTION:\n{jd_text}\n\nRESUME ({cand['candidateName']}):\n{cand['text'][:8000]}"
                    )
                    resp = client.models.generate_content(
                        model=GEMINI_MODEL,
                        contents=prompt,
                        config=types.GenerateContentConfig(
                            system_instruction="Unbiased technical recruiter. Return ONLY valid JSON.",
                            response_mime_type="application/json",
                            response_schema=GeminiScreeningSchema,
                            temperature=0.2,
                        ),
                    )
                    parsed = json.loads(resp.text)
                    parsed["tfidfSimilarity"] = nlp_res["tfidfSimilarity"]
                    parsed["latencyMs"] = round((time.perf_counter() - g_t0) * 1000, 2)
                    parsed["engine"] = f"Python FastAPI + Gemini ({GEMINI_MODEL})"
                    final = parsed
                    used_gemini = True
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
            "engineUsed": "Python FastAPI + Gemini" if used_gemini else "Python FastAPI + Cloud TF-IDF",
            "totalLatencyMs": round((time.perf_counter() - t0) * 1000, 2),
            "count": len(results),
            "results": results,
        }
