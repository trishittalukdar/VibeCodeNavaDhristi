"""
DetectingModule: Document & Resume Validation Classifier.
Runs strictly BEFORE any resume-to-JD scoring to reject:
1. Job Description / hiring-post echoes (e.g. uploaded JD .txt files)
2. Non-resume documents (essays, code snippets, logs, receipts, random notes)
3. Invalid, empty, or overly noisy text inputs
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal, TypedDict

DocType = Literal["resume", "job_description", "non_resume_text", "invalid_or_empty"]

# Optimal per-format resume file size caps (also safe under Vercel's 4.5 MB serverless limit)
MAX_FILE_SIZE_BYTES: dict[str, int] = {
    ".pdf": 4 * 1024 * 1024,   # 4 MB max (optimal resume PDF: 50 KB - 2 MB)
    ".docx": 3 * 1024 * 1024,  # 3 MB max (optimal resume DOCX: 20 KB - 500 KB)
    ".txt": 512 * 1024,        # 512 KB max (optimal resume TXT: 2 KB - 25 KB)
}


def validate_resume_file_size(raw_bytes: bytes, file_name: str) -> None:
    """Validate non-empty and per-format optimal maximum resume file size."""
    if not raw_bytes:
        raise ValueError(f"Uploaded file '{file_name}' is empty (0 bytes).")

    ext = Path(file_name).suffix.lower()
    max_bytes = MAX_FILE_SIZE_BYTES.get(ext)
    if max_bytes is None:
        raise ValueError(
            f"Unsupported file type '{ext}' for '{file_name}'. Supported formats: .pdf, .docx, .txt."
        )

    if len(raw_bytes) > max_bytes:
        limit_str = f"{max_bytes // (1024 * 1024)} MB" if max_bytes >= 1024 * 1024 else f"{max_bytes // 1024} KB"
        actual_mb = len(raw_bytes) / (1024 * 1024)
        actual_str = f"{actual_mb:.2f} MB" if actual_mb >= 1.0 else f"{max(1, len(raw_bytes) // 1024)} KB"
        raise ValueError(
            f"File '{file_name}' ({actual_str}) exceeds the {limit_str} optimal resume limit for {ext} files."
        )


class DetectionResult(TypedDict):
    isResume: bool
    confidence: int  # 0 to 100
    docType: DocType
    reasons: list[str]
    warnings: list[str]


_SECTION_HEADING_KEYWORDS_RE = re.compile(
    r"^(?:professional\s+summary|career\s+summary|executive\s+summary|summary|profile|objective|"
    r"work\s+experience|professional\s+experience|experience|employment\s+history|career\s+history|"
    r"technical\s+skills|core\s+skills|key\s+skills|skills|competencies|"
    r"education|academic\s+background|qualifications|projects|key\s+projects|"
    r"certifications|awards|publications|internships?)\b",
    re.I,
)

_FAKE_PLACEHOLDER_RE = re.compile(
    r"\b(?:lorem\s+ipsum|dolor\s+sit\s+amet|asdf|qwerty|fake\s+resume|dummy\s+resume|"
    r"sample\s+text|placeholder\s+text|test\s+document|just\s+testing)\b",
    re.I,
)

_COVER_LETTER_RE = re.compile(
    r"\b(?:dear\s+hiring\s+manager|to\s+whom\s+it\s+may\s+concern|i\s+am\s+writing\s+to\s+apply|"
    r"please\s+find\s+my\s+resume\s+attached|sincerely,|warm\s+regards,)\b",
    re.I,
)


def _extract_section_hits(text: str) -> list[str]:
    """Detect genuine resume section headers (short labels or 'HEADER:' lines, not prose sentences)."""
    hits: set[str] = set()
    for raw_line in text.splitlines():
        clean = re.sub(r"^[\s•\-*#]+", "", raw_line).strip()
        if not clean:
            continue
        m = _SECTION_HEADING_KEYWORDS_RE.match(clean)
        if not m:
            continue
        rest = clean[m.end() :].strip()
        word_count = len(clean.split())
        if rest.startswith(":") or (word_count <= 4 and len(clean) <= 42):
            hits.add(m.group(0).lower())
    return sorted(hits)

_JD_PHRASE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:we are seeking|we're seeking|we are looking for|we're looking for|we are hiring)\b", re.I),
    re.compile(r"\b(?:about the role|about the job|about the team|about us|role overview|position summary)\b", re.I),
    re.compile(r"\b(?:what you(?:'ll| will) do|what we offer|what you bring|your responsibilities|key responsibilities)\b", re.I),
    re.compile(r"\b(?:minimum qualifications|preferred qualifications|required qualifications|basic qualifications)\b", re.I),
    re.compile(r"\b(?:the ideal candidate|successful candidate will|candidates should have|priority must-have)\b", re.I),
    re.compile(r"\b(?:compensation|salary range|benefits include|equal opportunity employer|apply now|how to apply)\b", re.I),
    re.compile(r"\b(?:demonstrated mastery of|partner closely with cross-functional)\b", re.I),
)

_JD_SECTION_HEADER_RE = re.compile(
    r"(?im)^[\s•\-*#]*(?:responsibilities|requirements|qualifications|job description|job title|nice to have|perks & benefits)\s*:?"
)

_CONTACT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}"),
    re.compile(r"(?:\+?\d{1,3}[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}"),
    re.compile(r"(?:linkedin\.com/in/|github\.com/|behance\.net/|kaggle\.com/)", re.I),
)

_EDUCATION_RE = re.compile(
    r"\b(?:b\.?tech|b\.?e\.|b\.?sc|b\.?s\.|b\.?a\.|m\.?tech|m\.?sc|m\.?s\.|mba|ph\.?d|bachelor|master|doctorate|"
    r"university|college|institute of technology|polytechnic|cgpa|gpa|diploma)\b",
    re.I,
)

_CHRONOLOGY_RE = re.compile(
    r"\b(?:19|20)\d{2}\s*[-–—to]+\s*(?:(?:19|20)\d{2}|present|current|now)\b",
    re.I,
)

_ACTION_BULLET_RE = re.compile(
    r"(?im)^\s*[-•*]\s+(?:architected|built|created|developed|designed|deployed|engineered|implemented|"
    r"improved|integrated|led|managed|automated|optimized|reduced|launched|maintained|analyzed)\b"
)

_CODE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?m)^\s*(?:import|from\s+\w+\s+import|def\s+\w+|class\s+\w+\s*[:(]|function\s+\w+|const\s+\w+\s*=|let\s+\w+\s*=|<\!DOCTYPE|<html|<div)\b"),
    re.compile(r"(?i)\b(?:SELECT\s+.+\s+FROM\s+\w+|CREATE\s+TABLE|Traceback\s+\(most recent call last\))\b"),
)

_NON_RESUME_DOC_RE = re.compile(
    r"(?i)\b(?:invoice\s*(?:no|number|#)|subtotal|grand\s+total|tax\s+amount|receipt|order\s+id|"
    r"chapter\s+\d+|dear\s+diary|meeting\s+minutes|agenda\s+items|terms\s+and\s+conditions|privacy\s+policy)\b"
)


def sanitize_document_text(text: str) -> str:
    """Normalize uploaded document text consistently across PDF, DOCX, and TXT."""
    cleaned = str(text or "").replace("\r\n", "\n").replace("\r", "\n").replace("\x00", " ")
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in cleaned.splitlines()]
    joined = "\n".join(lines)
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


def _normalize_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9+#]{2,}", text.lower())


def _shingle_overlap(text_a: str, text_b: str, k: int = 4) -> tuple[float, float]:
    """
    Return (jaccard_kgram, containment_in_jd) between candidate doc (A) and target JD (B).
    High containment/jaccard indicates verbatim or lightly edited JD echo.
    """
    wa = _normalize_words(text_a)
    wb = _normalize_words(text_b)
    if len(wa) < k or len(wb) < k:
        set_a, set_b = set(wa), set(wb)
        if not set_a or not set_b:
            return 0.0, 0.0
        inter = len(set_a & set_b)
        return inter / len(set_a | set_b), inter / len(set_a)

    sh_a = {tuple(wa[i : i + k]) for i in range(len(wa) - k + 1)}
    sh_b = {tuple(wb[i : i + k]) for i in range(len(wb) - k + 1)}
    inter = len(sh_a & sh_b)
    jaccard = inter / len(sh_a | sh_b)
    containment = inter / len(sh_a)
    return jaccard, containment


def _line_mirror_ratio(doc_text: str, jd_text: str) -> float:
    doc_lines = [ln.strip().lower() for ln in doc_text.splitlines() if len(ln.strip()) >= 18]
    jd_lines = {ln.strip().lower() for ln in jd_text.splitlines() if len(ln.strip()) >= 18}
    if not doc_lines or not jd_lines:
        return 0.0
    hits = sum(1 for ln in doc_lines if ln in jd_lines)
    return hits / len(doc_lines)


def detect_resume_document(
    document_text: str,
    jd_title: str = "",
    jd_text: str = "",
    file_name: str = "",
) -> DetectionResult:
    """
    Validate whether extracted document text represents a genuine candidate resume
    rather than an echoed Job Description, non-resume text, or empty/corrupt dump.
    """
    normalized = sanitize_document_text(document_text)
    words = _normalize_words(normalized)
    lines = [ln for ln in normalized.splitlines() if ln.strip()]

    # Placeholder notice for scanned PDFs awaiting Vision OCR should not crash upload UI
    if normalized.startswith("[Scanned/Canva PDF ready for Vision OCR]"):
        return {
            "isResume": True,
            "confidence": 60,
            "docType": "resume",
            "reasons": ["Scanned PDF queued for Vision OCR validation."],
            "warnings": ["Vision OCR still required before final scoring."],
        }

    # 1. Invalid / empty / too-short text gate
    if len(normalized) < 80 or len(words) < 25:
        return {
            "isResume": False,
            "confidence": 96,
            "docType": "invalid_or_empty",
            "reasons": [
                f"Not a resume: too short ({len(words)} words, {len(normalized)} chars) for structured candidate history.",
                "A proper resume needs career experience, education, or skills sections.",
            ],
            "warnings": ["Auto-excluded: upload a complete PDF, DOCX, or TXT resume."],
        }

    # Check alphanumeric richness & fake/placeholder/keyword-spam dumps
    alpha_chars = sum(1 for ch in normalized if ch.isalpha())
    unique_ratio = len(set(words)) / max(1, len(words))
    if alpha_chars / max(1, len(normalized)) < 0.42 or unique_ratio < 0.25:
        return {
            "isResume": False,
            "confidence": 95,
            "docType": "invalid_or_empty",
            "reasons": ["Not a resume: symbol noise, repetitive keyword stuffing, or corrupt text detected."],
            "warnings": ["Auto-excluded because file content is not a proper resume."],
        }

    if _FAKE_PLACEHOLDER_RE.search(normalized):
        return {
            "isResume": False,
            "confidence": 97,
            "docType": "non_resume_text",
            "reasons": ["Not a resume: fake or placeholder text detected (e.g., Lorem Ipsum / dummy text)."],
            "warnings": ["Auto-excluded from resume screening."],
        }

    # 2. Compute positive resume structure signals
    section_hits = _extract_section_hits(normalized)
    contact_hits = sum(1 for pat in _CONTACT_PATTERNS if pat.search(normalized))
    edu_hit = bool(_EDUCATION_RE.search(normalized))
    chron_hits = len(_CHRONOLOGY_RE.findall(normalized))
    bullet_hits = len(_ACTION_BULLET_RE.findall(normalized))
    years_claim = bool(re.search(r"\b\d+(?:\.\d+)?\+?\s*(?:years?|yrs?)\s+(?:of\s+)?(?:experience|hands-on|internship)", normalized, re.I))

    first_line = lines[0] if lines else ""
    looks_like_name_header = bool(
        2 < len(first_line) <= 45
        and re.fullmatch(r"[A-Za-z\s.'-]+", first_line)
        and len(first_line.split()) in {2, 3, 4}
        and not re.search(r"\b(?:job|description|responsibilities|requirements|invoice|chapter|notes|readme)\b", first_line, re.I)
    )

    resume_signals = 0
    if len(section_hits) >= 2:
        resume_signals += 3
    elif len(section_hits) == 1:
        resume_signals += 1
    if contact_hits >= 1:
        resume_signals += 2
    if edu_hit:
        resume_signals += 2
    if chron_hits >= 1:
        resume_signals += 2
    if bullet_hits >= 2:
        resume_signals += 2
    elif bullet_hits == 1:
        resume_signals += 1
    if looks_like_name_header:
        resume_signals += 1
    if years_claim:
        resume_signals += 1

    # 3. Job Description / Hiring Post Mirror check
    jd_combined = sanitize_document_text(f"{jd_title}\n{jd_text}")
    jaccard_4g, contain_4g = _shingle_overlap(normalized, jd_combined, k=4) if jd_combined else (0.0, 0.0)
    line_mirror = _line_mirror_ratio(normalized, jd_combined) if jd_combined else 0.0
    jd_phrase_hits = sum(1 for pat in _JD_PHRASE_PATTERNS if pat.search(normalized))
    jd_header_hits = len(_JD_SECTION_HEADER_RE.findall(normalized))
    has_strong_cv_identity = (contact_hits >= 1 and edu_hit and chron_hits >= 1)

    reasons: list[str] = []
    warnings: list[str] = []

    is_jd_echo = False
    if jd_combined and (contain_4g >= 0.35 or jaccard_4g >= 0.30 or line_mirror >= 0.40) and not has_strong_cv_identity:
        is_jd_echo = True
        reasons.append(
            f"Matches the target Job Description phrasing ({int(round(max(contain_4g, jaccard_4g, line_mirror) * 100))}% phrase/line echo)."
        )
    if (jd_phrase_hits >= 2 or (jd_phrase_hits >= 1 and jd_header_hits >= 2)) and not has_strong_cv_identity and (resume_signals < 7 or (contact_hits == 0 and chron_hits == 0)):
        is_jd_echo = True
        reasons.append("Contains employer/hiring-post language (e.g., 'We are seeking', 'Responsibilities', 'Requirements') rather than candidate history.")

    if is_jd_echo:
        if not contact_hits:
            reasons.append("Missing candidate contact details (email, phone, GitHub/LinkedIn).")
        if not edu_hit and not chron_hits:
            reasons.append("No candidate education credentials or employment date ranges detected.")
        warnings.append("Job descriptions uploaded as candidate files are blocked from scoring (forced to 0%).")
        conf = min(99, max(82, int(round(75 + max(contain_4g, line_mirror) * 20 + jd_phrase_hits * 4))))
        return {
            "isResume": False,
            "confidence": conf,
            "docType": "job_description",
            "reasons": reasons,
            "warnings": warnings,
        }

    # 4. Non-resume code / invoice / essay / arbitrary dump check
    code_hits = sum(len(pat.findall(normalized)) for pat in _CODE_PATTERNS)
    non_res_marker = bool(_NON_RESUME_DOC_RE.search(normalized))
    punctuation_density = (normalized.count("{") + normalized.count("}") + normalized.count(";")) / max(1, len(normalized))

    if (code_hits >= 3 or punctuation_density > 0.03) and resume_signals < 5:
        return {
            "isResume": False,
            "confidence": 92,
            "docType": "non_resume_text",
            "reasons": [
                "Document appears to be source code, configuration, or structured logs rather than a resume.",
                "Lacks candidate profile, education, and employment timeline structure.",
            ],
            "warnings": ["Scored 0% because non-resume technical files are excluded from matching."],
        }

    if non_res_marker and resume_signals < 5:
        return {
            "isResume": False,
            "confidence": 89,
            "docType": "non_resume_text",
            "reasons": ["Document resembles a business document, notes, or article rather than a candidate CV."],
            "warnings": ["Scored 0% until a structured resume is provided."],
        }

    if _COVER_LETTER_RE.search(normalized) and len(section_hits) < 2:
        return {
            "isResume": False,
            "confidence": 91,
            "docType": "non_resume_text",
            "reasons": ["Not a resume: document appears to be a cover letter or email rather than a structured CV."],
            "warnings": ["Auto-excluded because cover letters are not structured resumes."],
        }

    # Threshold check: genuine resumes should accumulate >= 5 resume structural points with real structure
    if resume_signals < 5 or len(section_hits) == 0 or (contact_hits == 0 and not edu_hit and chron_hits == 0):
        if not section_hits:
            reasons.append("Missing standard resume sections (Experience, Education, Skills, Projects).")
        if not contact_hits:
            reasons.append("No candidate identity or contact markers found (email, phone, LinkedIn/GitHub).")
        if not edu_hit and not chron_hits:
            reasons.append("No work timeline date ranges (e.g., 2022 - Present) or education history found.")
        if bullet_hits == 0:
            reasons.append("Lacks project or experience achievement statements.")
        warnings.append("Arbitrary text or notes are flagged as non-resume and cannot inflate match percentages.")
        conf = min(96, max(76, 94 - resume_signals * 5))
        return {
            "isResume": False,
            "confidence": conf,
            "docType": "non_resume_text",
            "reasons": reasons,
            "warnings": warnings,
        }

    # Valid resume verified
    matched_signals_desc: list[str] = []
    if len(section_hits) >= 2:
        matched_signals_desc.append(f"Structured CV sections ({len(section_hits)} detected)")
    if contact_hits:
        matched_signals_desc.append("Candidate contact/profile markers found")
    if edu_hit or chron_hits:
        matched_signals_desc.append("Career timeline / education credentials verified")
    if bullet_hits:
        matched_signals_desc.append(f"Experience/project bullets ({bullet_hits} matched)")

    if file_name.lower().endswith(".txt") and not contact_hits:
        warnings.append("Plain TXT resume validated, though explicit contact details were not detected.")

    conf = min(99, max(68, 52 + resume_signals * 4))
    return {
        "isResume": True,
        "confidence": conf,
        "docType": "resume",
        "reasons": matched_signals_desc or ["Valid candidate resume structure detected."],
        "warnings": warnings,
    }


def build_rejected_screening_result(
    candidate_name: str,
    jd_title: str,
    detection: DetectionResult,
    latency_ms: float = 0.3,
    engine: str = "DetectingModule Gate",
) -> dict[str, Any]:
    """Return a zero-score payload for non-resume or JD-echo inputs."""
    doc_type = detection["docType"]
    status_map = {
        "job_description": "Not a Resume (JD Echo)",
        "non_resume_text": "Not a Resume",
        "invalid_or_empty": "Not a Resume (Invalid)",
    }
    doc_status = status_map.get(doc_type, "Not a Resume")
    primary_reason = (detection["reasons"] or ["Uploaded text is not a valid candidate resume."])[0]

    return {
        "isResume": False,
        "excluded": True,
        "detection": detection,
        "documentStatus": doc_status,
        "overallScore": 0,
        "skillsScore": 0,
        "experienceScore": 0,
        "roleAlignmentScore": 0,
        "educationScore": 0,
        "educationSummary": "Not Applicable",
        "yearsExperience": "0 yrs",
        "matchedSkills": [],
        "missingSkills": [],
        "bonusSkills": [],
        "executiveSummary": f"Blocked by DetectingModule ({doc_status}) for {jd_title}: {primary_reason}",
        "keyExperiencePhrases": [],
        "interviewQuestions": [],
        "tfidfSimilarity": 0.0,
        "latencyMs": round(latency_ms, 2),
        "engine": engine,
        "confidenceScore": detection["confidence"],
        "riskLevel": f"Blocked • {doc_status}",
        "riskTone": "rose",
        "radarDimensions": {
            "technicalDepth": 0,
            "domainFit": 0,
            "projectExecution": 0,
            "toolingBreadth": 0,
            "roleAlignment": 0,
        },
        "scoreDrivers": [
            {
                "label": f"DetectingModule Gate ({doc_status})",
                "impact": -100,
                "signal": "; ".join(detection["reasons"][:2]),
            }
        ],
        "reliabilityMetrics": {
            "extractionIntegrity": 35 if doc_type == "invalid_or_empty" else 88,
            "signalCoverage": 0,
            "scoringConsistency": 100,
        },
    }
