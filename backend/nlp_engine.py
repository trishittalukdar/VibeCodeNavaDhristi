"""
Local NLP screening engine using scikit-learn TF-IDF cosine similarity,
expanded skill taxonomy matching, education/experience extraction, and XAI telemetry.
"""

from __future__ import annotations

import re
import time
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from .ai_providers import compute_xai_telemetry
    from .detecting_module import build_rejected_screening_result, detect_resume_document, sanitize_document_text
except ImportError:
    from ai_providers import compute_xai_telemetry
    from detecting_module import build_rejected_screening_result, detect_resume_document, sanitize_document_text

KNOWN_TECH_SKILLS: list[str] = [
    "Python", "JavaScript", "TypeScript", "React", "Node.js", "Next.js", "Tailwind CSS",
    "FastAPI", "Django", "Flask", "PyTorch", "TensorFlow", "Scikit-learn", "NLP", "LLMs",
    "RAG", "HuggingFace", "LangChain", "OpenAI", "Gemini", "Claude", "Embeddings",
    "SQL", "PostgreSQL", "MySQL", "MongoDB", "Redis", "Docker", "Kubernetes",
    "AWS", "GCP", "Azure", "Terraform", "Git", "GitHub Actions", "CI/CD", "Linux",
    "REST APIs", "GraphQL", "Power BI", "Tableau", "Pandas", "NumPy", "Excel",
    "Statistics", "Data Visualization", "A/B Testing", "Cohort Analysis", "Figma", "HTML", "CSS",
    "MLflow", "Java", "Spring Boot", "C++", "C#", "C", "Rust", "Go", "RTOS",
    "Embedded Rust", "Unreal Engine", "Unity", "Behavior Trees", "FHIR", "HL7",
    "BioBERT", "dbt", "Snowflake", "BigQuery", "Airflow", "Apache Spark", "Pytest", "Jest",
    "Angular", "Vue", "Svelte", "Express", "Machine Learning", "Deep Learning", "Computer Vision",
]


def clamp(val: float | int, min_val: int, max_val: int) -> int:
    """Clamp numeric score safely within [min_val, max_val]."""
    try:
        num = int(round(float(val)))
    except (TypeError, ValueError):
        num = min_val
    return max(min_val, min(max_val, num))


def _skill_regex(skill: str) -> re.Pattern[str]:
    """Build a boundary-safe case-insensitive regex for skill tokens like C++ or Node.js."""
    escaped = re.escape(skill.strip())
    return re.compile(rf"(?:^|[^a-zA-Z0-9]){escaped}(?:[^a-zA-Z0-9]|$)", re.IGNORECASE)


def compute_tfidf_similarity(jd_text: str, resume_text: str) -> float:
    """Compute TF-IDF cosine similarity between Job Description and resume text."""
    docs = [jd_text.strip(), resume_text.strip()]
    if not docs[0] or not docs[1]:
        return 0.0

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    try:
        tfidf_matrix = vectorizer.fit_transform(docs)
        sim = float(cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0])
        return max(0.0, min(1.0, sim))
    except ValueError:
        return 0.0


def extract_years_experience(text: str) -> float:
    """Extract years of experience using explicit phrases or date-range heuristics."""
    explicit_matches = re.findall(r"(\d+(?:\.\d+)?)\+?\s*(?:years?|yrs?)", text, re.IGNORECASE)
    if explicit_matches:
        return max(float(m) for m in explicit_matches)

    ranges = re.findall(r"(20\d{2})\s*[-–—]\s*(20\d{2}|present|current)", text, re.IGNORECASE)
    if ranges:
        total = 0.0
        for start_str, end_str in ranges:
            start_yr = int(start_str)
            end_yr = 2026 if end_str.lower() in {"present", "current"} else int(end_str)
            if end_yr >= start_yr:
                total += max(0.5, float(end_yr - start_yr))
        if total > 0:
            return min(total, 15.0)
    return 1.0


def extract_education_score(text: str) -> tuple[int, str]:
    """Extract normalized education score and label."""
    if re.search(r"ph\.?d|doctorate", text, re.IGNORECASE):
        return 96, "Ph.D. / Doctorate"
    if re.search(r"m\.?tech|master|m\.?sc|m\.?s\.|mba", text, re.IGNORECASE):
        return 92, "Master's Degree"
    if re.search(r"b\.?tech|b\.?e\.|b\.?sc|bachelor|computer science|information technology|data science", text, re.IGNORECASE):
        stem = bool(re.search(r"computer science|information technology|data science|ai|software|engineering", text, re.IGNORECASE))
        return (88, "STEM / CS Degree") if stem else (76, "Bachelor's Degree")
    return 65, "Degree / Diploma"


def analyze_with_nlp(
    resume_text: str,
    candidate_name: str,
    jd_title: str,
    jd_text: str,
    priority_skills: list[str],
    weights: dict[str, int],
    source_type: str = "TEXT",
    required_exp_years: float = 0.0,
    scoring_options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Run deterministic scikit-learn TF-IDF + depth-aware skill matching +
    experience-target calibration + XAI telemetry.
    """
    t0 = time.perf_counter()
    normalized_resume = sanitize_document_text(resume_text)
    detection = detect_resume_document(
        normalized_resume,
        jd_title=jd_title,
        jd_text=jd_text,
        file_name=candidate_name,
    )
    if not detection["isResume"]:
        return build_rejected_screening_result(
            candidate_name=candidate_name,
            jd_title=jd_title,
            detection=detection,
            latency_ms=(time.perf_counter() - t0) * 1000,
            engine="Python NLP (DetectingModule Gate)",
        )

    resume_text = normalized_resume
    opts = scoring_options or {}
    depth_scoring = bool(opts.get("depthScoring", True))
    impact_boost = bool(opts.get("impactBoost", True))
    strict_skills = bool(opts.get("strictSkills", False))

    jd_combined = f"{jd_title} {jd_text}".lower()

    target_skills = (
        [s.strip() for s in priority_skills if s.strip()]
        if priority_skills
        else [s for s in KNOWN_TECH_SKILLS if _skill_regex(s).search(jd_combined)]
    )

    matched_skills: list[str] = []
    missing_skills: list[str] = []
    depth_hits = 0

    for skill in target_skills:
        hits = len(_skill_regex(skill).findall(resume_text))
        if hits > 0:
            matched_skills.append(skill)
            if hits >= 2:
                depth_hits += 1
        else:
            missing_skills.append(skill)

    target_lower = {s.lower() for s in target_skills}
    bonus_skills = [
        skill
        for skill in KNOWN_TECH_SKILLS
        if skill.lower() not in target_lower and _skill_regex(skill).search(resume_text)
    ][:6]

    if target_skills:
        base_coverage = (len(matched_skills) / len(target_skills)) * 92.0
        depth_bonus = min(8.0, (depth_hits / max(1, len(target_skills))) * 10.0) if depth_scoring else (len(matched_skills) / len(target_skills)) * 6.0
        bonus_credit = min(5.0, len(bonus_skills) * 1.2)
        skills_score = clamp(base_coverage + depth_bonus + (bonus_credit if matched_skills else 0.0), 10, 100)
    else:
        skills_score = clamp(45 + len(bonus_skills) * 7, 35, 92)

    yrs = extract_years_experience(resume_text)
    yrs_fmt = int(yrs) if yrs.is_integer() else round(yrs, 1)
    years_experience = f"{yrs_fmt} yr{'' if yrs_fmt == 1 else 's'}"

    req_exp = max(0.0, float(required_exp_years or 0.0))
    if req_exp > 0:
        ratio = yrs / req_exp
        if yrs >= req_exp:
            experience_score = clamp(84 + min(15, round((yrs - req_exp) * 4.5)), 84, 99)
        else:
            experience_score = clamp(round(28 + ratio * 55), 20, 83)
    else:
        experience_score = clamp(52 + min(yrs, 8.0) * 5.8, 42, 98)

    tfidf_sim = compute_tfidf_similarity(f"{jd_title}\n{jd_text}", resume_text)
    title_words = [w for w in re.findall(r"[a-zA-Z0-9+#]{3,}", jd_title.lower()) if w not in {"and", "the", "for", "with"}]
    title_hits = sum(1 for w in title_words if w in resume_text.lower())
    title_bonus = min(14, round((title_hits / max(1, len(title_words))) * 14)) if title_words else 0
    role_alignment_score = clamp(tfidf_sim * 185 + title_bonus, 30, 97)
    edu_score, edu_label = extract_education_score(resume_text)

    w_skills = float(weights.get("skills", 50)) / 100.0
    if "experience" in weights and "education" in weights:
        w_exp = float(weights.get("experience", 35)) / 100.0
        w_edu = float(weights.get("education", 15)) / 100.0
    else:
        w_exp = float(weights.get("exp", 40)) / 100.0
        w_edu = 0.0

    impact_pattern = re.compile(
        r"\d+%|\d+k|\d+M|\$\d+|improved|built|architected|developed|designed|automated|reduced|scaled",
        re.IGNORECASE,
    )
    key_phrases: list[str] = []
    metric_lines = 0
    for raw_line in resume_text.splitlines():
        line = re.sub(r"^[-•*]\s*", "", raw_line.strip())
        if len(line) > 25 and impact_pattern.search(line):
            metric_lines += 1
            if len(key_phrases) < 3:
                key_phrases.append(line[:95])

    exp_combined = (experience_score * 0.52) + (role_alignment_score * 0.48)
    raw_overall = (skills_score * w_skills) + (exp_combined * w_exp) + (edu_score * w_edu)
    if impact_boost:
        raw_overall += min(5.0, metric_lines * 1.5)
    if strict_skills and target_skills and (len(matched_skills) / len(target_skills)) < 0.5:
        raw_overall -= min(10.0, (0.5 - (len(matched_skills) / len(target_skills))) * 20.0)
    overall_score = clamp(raw_overall, 10, 99)

    gap_clause = (
        f"Key areas to probe during human review include {', '.join(missing_skills[:3])}."
        if missing_skills
        else "Strong technical alignment across all core requirements."
    )
    exp_req_note = ""
    if req_exp > 0:
        exp_req_note = f" vs {req_exp:g}+ yr JD target"

    executive_summary = (
        f"{candidate_name} demonstrates {years_experience} of relevant experience{exp_req_note} and matches "
        f"{len(matched_skills)} of {len(target_skills)} priority skills for {jd_title}. {gap_clause}"
    )

    q1 = (
        f"Your resume doesn't mention {missing_skills[0]}. Have you worked with it or an equivalent tool in production?"
        if missing_skills
        else f"Walk us through the most complex {matched_skills[0] if matched_skills else 'technical'} system you've architected."
    )
    q2 = "Can you quantify the measurable impact of your recent project work and how you validated results?"
    q3 = (
        f"How would you approach ramping up on {missing_skills[1]} within your first 30 days?"
        if len(missing_skills) > 1
        else "How do you handle debugging, testing, and code reviews in fast-paced engineering teams?"
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

    base_result: dict[str, Any] = {
        "isResume": True,
        "detection": detection,
        "documentStatus": "Verified Resume",
        "overallScore": overall_score,
        "skillsScore": clamp(skills_score, 0, 100),
        "experienceScore": experience_score,
        "roleAlignmentScore": role_alignment_score,
        "educationScore": edu_score,
        "educationSummary": edu_label,
        "yearsExperience": years_experience,
        "matchedSkills": matched_skills,
        "missingSkills": missing_skills,
        "bonusSkills": bonus_skills,
        "executiveSummary": executive_summary,
        "keyExperiencePhrases": key_phrases,
        "interviewQuestions": [q1, q2, q3],
        "tfidfSimilarity": round(tfidf_sim, 4),
        "latencyMs": elapsed_ms,
        "engine": "Python NLP (Scikit-learn TF-IDF)",
    }

    xai = compute_xai_telemetry(
        base_result,
        target_skills,
        source_type=source_type,
        word_count=len(resume_text.split()),
    )
    base_result.update(xai)
    return base_result
