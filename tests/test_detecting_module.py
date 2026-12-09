"""
Verification tests for DetectingModule and scoring hard-gates across:
1. backend/detecting_module.py
2. backend/nlp_engine.py
3. api/index.py
4. Frontend JS DetectingModule + analyzeWithLocalNLP in index.html
"""

from __future__ import annotations

import ast
import json
import pathlib
import py_compile
import re
import subprocess
import sys
import types

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Lightweight stubs if FastAPI/sklearn/pypdf/dotenv aren't installed locally
if "dotenv" not in sys.modules:
    dotenv_mod = types.ModuleType("dotenv")
    dotenv_mod.load_dotenv = lambda *a, **kw: None
    sys.modules["dotenv"] = dotenv_mod

if "pypdf" not in sys.modules:
    pypdf_mod = types.ModuleType("pypdf")
    pypdf_mod.PdfReader = object
    sys.modules["pypdf"] = pypdf_mod

if "pydantic" not in sys.modules:
    pyd_mod = types.ModuleType("pydantic")

    class _BaseModel:
        def __init__(self, **kw):
            for k, v in kw.items():
                setattr(self, k, v)

    pyd_mod.BaseModel = _BaseModel
    pyd_mod.Field = lambda *a, **kw: None
    sys.modules["pydantic"] = pyd_mod

if "fastapi" not in sys.modules:
    fa_mod = types.ModuleType("fastapi")
    fa_mw = types.ModuleType("fastapi.middleware")
    fa_cors = types.ModuleType("fastapi.middleware.cors")
    fa_resp = types.ModuleType("fastapi.responses")

    class _FastAPI:
        def __init__(self, *a, **kw): pass
        def add_middleware(self, *a, **kw): pass
        def get(self, *a, **kw): return lambda fn: fn
        def post(self, *a, **kw): return lambda fn: fn

    class _HTTPException(Exception):
        def __init__(self, status_code=400, detail=""):
            self.status_code = status_code
            self.detail = detail

    fa_mod.FastAPI = _FastAPI
    fa_mod.File = lambda *a, **kw: None
    fa_mod.Form = lambda *a, **kw: None
    fa_mod.HTTPException = _HTTPException
    fa_mod.UploadFile = object
    fa_cors.CORSMiddleware = object
    fa_resp.FileResponse = object
    fa_resp.JSONResponse = dict
    sys.modules["fastapi"] = fa_mod
    sys.modules["fastapi.middleware"] = fa_mw
    sys.modules["fastapi.middleware.cors"] = fa_cors
    sys.modules["fastapi.responses"] = fa_resp

if "sklearn" not in sys.modules:
    sk = types.ModuleType("sklearn")
    sk_fe = types.ModuleType("sklearn.feature_extraction")
    sk_fe_t = types.ModuleType("sklearn.feature_extraction.text")
    sk_m = types.ModuleType("sklearn.metrics")
    sk_mp = types.ModuleType("sklearn.metrics.pairwise")

    class _DummyVec:
        def __init__(self, **kw): pass
        def fit_transform(self, docs): return docs

    def _dummy_cos(a, b):
        wa = set(re.findall(r"[a-z0-9]+", a[0].lower()))
        wb = set(re.findall(r"[a-z0-9]+", b[0].lower()))
        return [[len(wa & wb) / max(1, len(wa | wb))]]

    sk_fe_t.TfidfVectorizer = _DummyVec
    sk_mp.cosine_similarity = _dummy_cos
    sys.modules["sklearn"] = sk
    sys.modules["sklearn.feature_extraction"] = sk_fe
    sys.modules["sklearn.feature_extraction.text"] = sk_fe_t
    sys.modules["sklearn.metrics"] = sk_m
    sys.modules["sklearn.metrics.pairwise"] = sk_mp

from backend.detecting_module import MAX_FILE_SIZE_BYTES, detect_resume_document, validate_resume_file_size
from backend.nlp_engine import analyze_with_nlp
import api.index as vercel_api

JD_TITLE = "AI/ML Software Engineer"
JD_TEXT = """We are seeking an AI/ML Software Engineer to build production NLP pipelines and LLM-powered applications.
Responsibilities:
- Design, train, and deploy Natural Language Processing (NLP) models using Python, PyTorch, and Scikit-learn.
- Build scalable inference APIs using FastAPI and Docker.
- Integrate Large Language Models (LLMs), embeddings, and retrieval-augmented generation (RAG) workflows.
Requirements:
- 2+ years of hands-on experience in Python and Machine Learning/NLP.
- B.Tech / B.S. in Computer Science or related technical field."""

SKILLS = ["Python", "NLP", "PyTorch", "FastAPI", "LLMs", "Docker", "SQL", "Scikit-learn"]
WEIGHTS = {"skills": 50, "experience": 35, "education": 15}

VALID_RESUME_TXT = """AARAV SHARMA
AI/ML Software Engineer | Bengaluru, India | aarav.sharma@example.com

SUMMARY
Machine Learning Engineer with 3.5 years of experience building production NLP pipelines, LLM agents, and Python microservices.

EXPERIENCE
Senior ML Engineer — FinTech Pulse (2024 - Present)
- Architected a resume parsing NLP pipeline using Python, PyTorch, and Scikit-learn, improving extraction accuracy by 22%.
- Built inference APIs with FastAPI and Docker handling 50k+ daily requests with SQL analytics.
- Integrated LLMs and RAG pipelines in production.

SKILLS
Python, PyTorch, NLP, LLMs, RAG, FastAPI, Docker, Scikit-learn, SQL

EDUCATION
B.Tech in Computer Science & Engineering"""

EXACT_JD_AS_TXT = JD_TEXT

PARAPHRASED_JD_TXT = """We are looking for a Senior AI/ML Engineer to join our platform team.
What you will do:
- Build production NLP models in Python, PyTorch, FastAPI, Docker, and SQL.
Minimum Qualifications:
- 3+ years of experience with LLMs and Scikit-learn.
- B.S. in Computer Science or related technical field."""

RANDOM_NOTES_TXT = """Grocery & Weekend Tasks
Need to buy coffee beans, oats, olive oil, and tomatoes before 6pm.
Remember to book dentist appointment for Thursday morning and water the balcony plants.
Also compare flight tickets for December holiday trip and pack chargers."""

CODE_SNIPPET_TXT = """import os
from fastapi import FastAPI
app = FastAPI()

def compute_score(candidate_skills, required_skills, multiplier_weight):
    const_val = len(candidate_skills) + len(required_skills);
    for item in candidate_skills:
        if item in required_skills:
            const_val = const_val + multiplier_weight;
    return {"score": const_val, "status": "ok"};"""

TOO_SHORT_TXT = "Hello world test."


def test_python_engines() -> None:
    # 1. Valid resume matching JD
    det_valid = detect_resume_document(VALID_RESUME_TXT, JD_TITLE, JD_TEXT, "Aarav.txt")
    assert det_valid["isResume"] is True, det_valid
    assert det_valid["docType"] == "resume", det_valid

    res_nlp = analyze_with_nlp(VALID_RESUME_TXT, "Aarav Sharma", JD_TITLE, JD_TEXT, SKILLS, WEIGHTS)
    res_cloud = vercel_api._analyze_nlp(VALID_RESUME_TXT, "Aarav Sharma", JD_TITLE, JD_TEXT, SKILLS, WEIGHTS)
    assert res_nlp["isResume"] is True and res_nlp["overallScore"] >= 70, res_nlp
    assert res_cloud["isResume"] is True and res_cloud["overallScore"] >= 70, res_cloud

    # 2. Exact JD uploaded as .txt -> MUST NOT score ~95%; MUST be blocked at 0%
    det_jd = detect_resume_document(EXACT_JD_AS_TXT, JD_TITLE, JD_TEXT, "jd_copy.txt")
    assert det_jd["isResume"] is False, det_jd
    assert det_jd["docType"] == "job_description", det_jd

    res_jd_nlp = analyze_with_nlp(EXACT_JD_AS_TXT, "Jd Copy", JD_TITLE, JD_TEXT, SKILLS, WEIGHTS)
    res_jd_cloud = vercel_api._analyze_nlp(EXACT_JD_AS_TXT, "Jd Copy", JD_TITLE, JD_TEXT, SKILLS, WEIGHTS)
    assert res_jd_nlp["isResume"] is False and res_jd_nlp["overallScore"] == 0, res_jd_nlp
    assert res_jd_cloud["isResume"] is False and res_jd_cloud["overallScore"] == 0, res_jd_cloud
    assert res_jd_nlp["matchedSkills"] == [], res_jd_nlp

    # 3. Paraphrased / external JD .txt -> blocked as job_description at 0%
    det_para = detect_resume_document(PARAPHRASED_JD_TXT, JD_TITLE, JD_TEXT, "other_jd.txt")
    assert det_para["isResume"] is False and det_para["docType"] == "job_description", det_para
    res_para = analyze_with_nlp(PARAPHRASED_JD_TXT, "Other Jd", JD_TITLE, JD_TEXT, SKILLS, WEIGHTS)
    assert res_para["overallScore"] == 0, res_para

    # 4. Random unrelated notes .txt -> blocked as non_resume_text at 0%
    det_rand = detect_resume_document(RANDOM_NOTES_TXT, JD_TITLE, JD_TEXT, "notes.txt")
    assert det_rand["isResume"] is False and det_rand["docType"] == "non_resume_text", det_rand
    res_rand = analyze_with_nlp(RANDOM_NOTES_TXT, "Notes", JD_TITLE, JD_TEXT, SKILLS, WEIGHTS)
    assert res_rand["overallScore"] == 0, res_rand

    # 5. Source code .txt -> blocked as non_resume_text at 0%
    det_code = detect_resume_document(CODE_SNIPPET_TXT, JD_TITLE, JD_TEXT, "app.txt")
    assert det_code["isResume"] is False and det_code["docType"] == "non_resume_text", det_code

    # 6. Too short / empty text -> blocked as invalid_or_empty at 0%
    det_short = detect_resume_document(TOO_SHORT_TXT, JD_TITLE, JD_TEXT, "short.txt")
    assert det_short["isResume"] is False and det_short["docType"] == "invalid_or_empty", det_short

    # 7. Fake essay / prose trap mentioning words like Experience, Summary, University, and dates -> MUST be rejected as Not a Resume
    fake_essay = (
        "Experience has taught many students how difficult finals feel at university during 2022 - 2024. "
        "Summary of the essay explores whether Python coding workshops help learners understand technology better "
        "over long semesters and campus hackathons without real work history or portfolio."
    )
    det_essay = detect_resume_document(fake_essay, JD_TITLE, JD_TEXT, "fake_essay.txt")
    assert det_essay["isResume"] is False and det_essay["docType"] == "non_resume_text", det_essay
    res_essay = analyze_with_nlp(fake_essay, "Fake Essay", JD_TITLE, JD_TEXT, SKILLS, WEIGHTS)
    assert res_essay["overallScore"] == 0 and res_essay["excluded"] is True and "Not a Resume" in res_essay["documentStatus"], res_essay

    # 8. Cover letter & Lorem Ipsum placeholder & keyword spam -> rejected as Not a Resume + excluded=True
    fake_lorem = "Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor incididunt ut labore et dolore magna aliqua. Python FastAPI Docker."
    fake_cover = (
        "Dear Hiring Manager,\n"
        "I am writing to apply for the AI/ML Software Engineer role at your company. "
        "During my degree at State University in 2022 - 2024 I studied Python and Docker deeply. "
        "Please find my resume attached.\nSincerely, Alex."
    )
    fake_spam = ("Python FastAPI PyTorch Docker SQL " * 12).strip()
    for fname, bad_text in [("lorem.docx", fake_lorem), ("cover.docx", fake_cover), ("spam.pdf", fake_spam)]:
        det_bad = detect_resume_document(bad_text, JD_TITLE, JD_TEXT, fname)
        assert det_bad["isResume"] is False, (fname, det_bad)
        res_bad = vercel_api._analyze_nlp(bad_text, fname, JD_TITLE, JD_TEXT, SKILLS, WEIGHTS)
        assert res_bad["overallScore"] == 0 and res_bad["excluded"] is True and "Not a Resume" in res_bad["documentStatus"], (fname, res_bad)


def test_frontend_js_detecting_module() -> None:
    html = ROOT.joinpath("index.html").read_text(encoding="utf-8")
    scripts = re.findall(r"<script(?:\s+[^>]*)?>(.*?)</script>", html, re.S)
    main_js = max(scripts, key=len)

    node_harness = """
const fs = require('fs');
const vm = require('vm');
const assert = require('assert');
const html = fs.readFileSync(process.argv[1], 'utf8');
const scripts = [...html.matchAll(/<script(?:\\s+[^>]*)?>([\\s\\S]*?)<\\/script>/g)].map(m => m[1]);
const mainJs = scripts.reduce((a, b) => (b.length > a.length ? b : a), '');
const startIdx = mainJs.indexOf('const DetectingModule = (() => {');
const endIdx = mainJs.indexOf('function computeCosineSimilarity');
assert(startIdx !== -1 && endIdx !== -1, 'Could not slice DetectingModule');
const snippet = mainJs.slice(startIdx, endIdx);

const ctx = {
  performance: { now: () => Date.now() },
  state: { settings: { depthScoring: true, impactBoost: true, strictSkills: false } },
  clamp: (v, min, max) => Math.max(min, Math.min(max, Number(v) || 0)),
  buildSkillRegex: (skill) => {
    const esc = String(skill || '').trim().replace(/[.*+?^${}()|[\\]\\\\]/g, '\\\\$&');
    return new RegExp('(^|[^a-zA-Z0-9.#+])' + esc + '(?=[^a-zA-Z0-9+#]|$)', 'gi');
  },
  computeCosineSimilarity: (a, b) => {
    const wa = new Set(a.toLowerCase().match(/[a-z0-9]+/g) || []);
    const wb = new Set(b.toLowerCase().match(/[a-z0-9]+/g) || []);
    let inter = 0; wa.forEach(w => { if (wb.has(w)) inter++; });
    return inter / Math.max(1, new Set([...wa, ...wb]).size);
  }
};
vm.runInNewContext(snippet + '\\nglobalThis.__EXPORTS__ = { DetectingModule, analyzeWithLocalNLP };', ctx);
const { DetectingModule, analyzeWithLocalNLP } = ctx.__EXPORTS__;

const payload = JSON.parse(process.argv[2]);
const dValid = DetectingModule.analyzeDocument(payload.validResume, { jdTitle: payload.jdTitle, jdText: payload.jdText, fileName: 'Aarav.txt' });
assert.strictEqual(dValid.isResume, true);
assert.strictEqual(dValid.docType, 'resume');
const rValid = analyzeWithLocalNLP({ candidateName: 'Aarav', fileName: 'Aarav.txt', text: payload.validResume }, payload.jdTitle, payload.jdText, payload.skills, payload.weights, 0);
assert(rValid.isResume === true && rValid.overallScore >= 70, 'Valid JS resume score too low: ' + rValid.overallScore);

const dJd = DetectingModule.analyzeDocument(payload.exactJd, { jdTitle: payload.jdTitle, jdText: payload.jdText, fileName: 'jd.txt' });
assert.strictEqual(dJd.isResume, false);
assert.strictEqual(dJd.docType, 'job_description');
const rJd = analyzeWithLocalNLP({ candidateName: 'JD File', fileName: 'jd.txt', text: payload.exactJd }, payload.jdTitle, payload.jdText, payload.skills, payload.weights, 0);
assert.strictEqual(rJd.isResume, false);
assert.strictEqual(rJd.overallScore, 0);
assert.strictEqual(rJd.matchedSkills.length, 0);

const dRand = DetectingModule.analyzeDocument(payload.randomNotes, { jdTitle: payload.jdTitle, jdText: payload.jdText, fileName: 'notes.txt' });
assert.strictEqual(dRand.isResume, false);
assert.strictEqual(dRand.docType, 'non_resume_text');
const rRand = analyzeWithLocalNLP({ candidateName: 'Notes', fileName: 'notes.txt', text: payload.randomNotes }, payload.jdTitle, payload.jdText, payload.skills, payload.weights, 0);
assert.strictEqual(rRand.isResume, false);
assert.strictEqual(rRand.excluded, true);
assert.strictEqual(rRand.documentStatus, 'Not a Resume');
assert.strictEqual(rRand.overallScore, 0);

const rEssay = analyzeWithLocalNLP({ candidateName: 'Fake Essay', fileName: 'essay.docx', text: payload.fakeEssay }, payload.jdTitle, payload.jdText, payload.skills, payload.weights, 0);
assert.strictEqual(rEssay.isResume, false);
assert.strictEqual(rEssay.excluded, true);
assert.strictEqual(rEssay.overallScore, 0);
console.log('JS DetectingModule tests PASSED:', { valid: rValid.overallScore, jdEcho: rJd.overallScore, randomTxt: rRand.overallScore, fakeEssay: rEssay.overallScore });
"""

    payload = json.dumps({
        "jdTitle": JD_TITLE,
        "jdText": JD_TEXT,
        "skills": SKILLS,
        "weights": WEIGHTS,
        "validResume": VALID_RESUME_TXT,
        "exactJd": EXACT_JD_AS_TXT,
        "randomNotes": RANDOM_NOTES_TXT,
        "fakeEssay": (
            "Experience has taught many students how difficult finals feel at university during 2022 - 2024. "
            "Summary of the essay explores whether Python coding workshops help learners understand technology better "
            "over long semesters and campus hackathons without real work history or portfolio."
        ),
    })
    proc = subprocess.run(
        ["node", "-e", node_harness, str(ROOT / "index.html"), payload],
        capture_output=True, text=True
    )
    if proc.returncode != 0:
        raise AssertionError(f"Node harness failed:\\nSTDOUT:{proc.stdout}\\nSTDERR:{proc.stderr}")
    print(proc.stdout.strip())


def test_syntax_and_sync() -> None:
    h1 = ROOT.joinpath("index.html").read_text(encoding="utf-8")
    h2 = ROOT.joinpath("ai_resume_screening_system.html").read_text(encoding="utf-8")
    h3 = ROOT.joinpath("public/index.html").read_text(encoding="utf-8")
    assert h1 == h2 == h3, "Synced HTML copies do not match!"

    for pyf in [
        "api/index.py",
        "backend/detecting_module.py",
        "backend/main.py",
        "backend/nlp_engine.py",
        "backend/parser.py",
        "backend/ai_providers.py",
    ]:
        src = ROOT.joinpath(pyf).read_text(encoding="utf-8")
        ast.parse(src, filename=pyf)
        py_compile.compile(str(ROOT / pyf), doraise=True)


def test_file_size_limits() -> None:
    assert MAX_FILE_SIZE_BYTES[".pdf"] == 4 * 1024 * 1024
    assert MAX_FILE_SIZE_BYTES[".docx"] == 3 * 1024 * 1024
    assert MAX_FILE_SIZE_BYTES[".txt"] == 512 * 1024

    validate_resume_file_size(b"a" * 1024, "resume.txt")
    validate_resume_file_size(b"a" * (2 * 1024 * 1024), "resume.docx")
    validate_resume_file_size(b"a" * (3 * 1024 * 1024), "resume.pdf")

    for bad_bytes, fname in [
        (b"", "empty.txt"),
        (b"a" * (512 * 1024 + 1), "huge_log.txt"),
        (b"a" * (3 * 1024 * 1024 + 1), "huge.docx"),
        (b"a" * (4 * 1024 * 1024 + 1), "huge.pdf"),
        (b"abc", "script.exe"),
    ]:
        try:
            validate_resume_file_size(bad_bytes, fname)
            raise AssertionError(f"Expected ValueError for {fname}")
        except ValueError:
            pass

    html = ROOT.joinpath("index.html").read_text(encoding="utf-8")
    assert "RESUME_SIZE_LIMITS" in html and "512 * 1024" in html


if __name__ == "__main__":
    test_file_size_limits()
    test_python_engines()
    test_frontend_js_detecting_module()
    test_syntax_and_sync()
    print("ALL DETECTINGMODULE & SCORING TESTS PASSED")
