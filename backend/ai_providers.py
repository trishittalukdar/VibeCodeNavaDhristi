"""
Multi-provider AI API adapter (Gemini, OpenAI, Anthropic, Groq, OpenRouter, Mistral,
and custom OpenAI-compatible endpoints) plus zero-key semantic/generative fallbacks
for Dynamic Search Suggestions, JD Auto-Fill, Vision OCR, and XAI Telemetry.
"""

from __future__ import annotations

import base64
import json
import os
import re
import time
from typing import Any, Optional

import urllib.request
try:
    import httpx
except ImportError:
    httpx = None  # type: ignore

try:
    from google import genai
    from google.genai import types
except ImportError:
    genai = None  # type: ignore
    types = None  # type: ignore

DEFAULT_MODELS: dict[str, str] = {
    "gemini": os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
    "openai": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
    "anthropic": os.getenv("ANTHROPIC_MODEL", "claude-3-5-haiku-latest"),
    "groq": os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
    "groq_vision": "meta-llama/llama-4-scout-17b-16e-instruct",
    "openrouter": os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct"),
    "mistral": os.getenv("MISTRAL_MODEL", "mistral-small-latest"),
}

ENV_KEY_MAP: dict[str, str] = {
    "gemini": "GEMINI_API_KEY",
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "groq": "GROQ_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "mistral": "MISTRAL_API_KEY",
}

OPENAI_COMPAT_URLS: dict[str, str] = {
    "openai": "https://api.openai.com/v1/chat/completions",
    "groq": "https://api.groq.com/openai/v1/chat/completions",
    "openrouter": "https://openrouter.ai/api/v1/chat/completions",
    "mistral": "https://api.mistral.ai/v1/chat/completions",
}

# Rich multi-domain skill graph ontology for zero-key dynamic generation
DOMAIN_CLUSTERS: list[dict[str, Any]] = [
    {
        "domain": "Embedded & Firmware Systems",
        "triggers": ["embedded", "firmware", "rtos", "microcontroller", "stm32", "esp32", "rust", "fpga", "verilog", "bare-metal", "driver", "iot", "kernel", "can bus", "spi", "i2c"],
        "skills": ["Embedded Rust", "C/C++", "RTOS", "HAL/Drivers", "SPI/I2C/UART", "JTAG/SWD", "DMA", "Memory Safety", "CAN Bus", "Oscilloscope Debugging"],
        "variants": ["Senior Embedded Systems Engineer", "Bare-Metal Firmware Architect", "IoT Edge Firmware Developer"],
        "focus": "deterministic low-level firmware, hardware abstraction layers, interrupt-driven peripherals, and memory-constrained real-time systems",
    },
    {
        "domain": "Clinical & Biomedical NLP / Healthcare AI",
        "triggers": ["clinical", "biomedical", "medical", "healthcare", "ehr", "fhir", "hl7", "hipaa", "bioinformatics", "genomics", "pharma", "radiology", "pubmed"],
        "skills": ["Clinical NLP", "Python", "PyTorch", "HuggingFace", "FHIR/HL7", "BioBERT", "Named Entity Recognition", "HIPAA Compliance", "SQL", "Biostatistics"],
        "variants": ["Biomedical NLP Scientist", "Healthcare AI Engineer", "Clinical Data & LLM Specialist"],
        "focus": "de-identified EHR text mining, medical entity normalization, clinical decision support models, and HIPAA-compliant ML pipelines",
    },
    {
        "domain": "Game AI & Real-Time Simulation",
        "triggers": ["game", "behavior tree", "unreal", "unity", "godot", "navmesh", "pathfinding", "shader", "physics", "gameplay", "npc", "robotics", "ros2", "simulation"],
        "skills": ["C++", "Behavior Trees", "A* / NavMesh", "Unreal Engine", "Unity / C#", "GOAP", "Utility AI", "State Machines", "Spatial Hashing", "Profiler Optimization"],
        "variants": ["Gameplay & AI Systems Engineer", "Autonomous Agent Behavior Programmer", "Simulation & Navigation Engineer"],
        "focus": "responsive NPC decision architectures, spatial pathfinding, frame-budgeted simulation loops, and designer-friendly AI tooling",
    },
    {
        "domain": "Growth, Product & Experimentation Analytics",
        "triggers": ["growth", "product analyst", "funnel", "retention", "cohort", "a/b", "experimentation", "attribution", "mixpanel", "amplitude", "saas", "monetization", "gtm"],
        "skills": ["SQL", "A/B Testing", "Cohort Analysis", "Python", "Amplitude/Mixpanel", "dbt", "Causal Inference", "Funnel Optimization", "Looker/Tableau", "Statistics"],
        "variants": ["Senior Product Analytics Lead", "Growth Experimentation Analyst", "Revenue & Retention Data Scientist"],
        "focus": "self-serve acquisition funnels, multi-variant experimentation, user activation diagnostics, and product-led revenue modeling",
    },
    {
        "domain": "AI / Machine Learning & LLMs",
        "triggers": ["ai", "ml", "machine learning", "nlp", "llm", "rag", "deep learning", "pytorch", "tensorflow", "transformer", "agent", "computer vision", "mlops"],
        "skills": ["Python", "PyTorch", "NLP", "LLMs", "RAG", "FastAPI", "Scikit-learn", "Docker", "SQL", "Vector Databases"],
        "variants": ["Applied AI & LLM Engineer", "MLOps & Inference Engineer", "NLP Systems Architect"],
        "focus": "production model training, RAG retrieval pipelines, low-latency inference APIs, and rigorous evaluation harnesses",
    },
    {
        "domain": "Full-Stack & Platform Engineering",
        "triggers": ["full-stack", "fullstack", "react", "next", "typescript", "node", "frontend", "backend", "fastapi", "django", "graphql", "saas", "web"],
        "skills": ["TypeScript", "React", "Python", "FastAPI", "PostgreSQL", "REST APIs", "Tailwind CSS", "Docker", "Git", "CI/CD"],
        "variants": ["Senior Full-Stack Product Engineer", "Platform & API Architect", "Frontend Systems Engineer"],
        "focus": "accessible reactive interfaces, resilient API contracts, relational query tuning, and end-to-end automated testing",
    },
    {
        "domain": "Cloud, DevOps & Security Engineering",
        "triggers": ["devops", "sre", "cloud", "kubernetes", "k8s", "terraform", "aws", "gcp", "azure", "security", "appsec", "devsecops", "soc", "cryptography", "zero trust"],
        "skills": ["Kubernetes", "Terraform", "AWS/GCP", "Docker", "CI/CD", "Observability", "Linux", "IAM & Zero Trust", "Python/Go", "Incident Response"],
        "variants": ["Site Reliability Engineer (SRE)", "Cloud Security Architect", "Platform Infrastructure Lead"],
        "focus": "reproducible infrastructure-as-code, zero-downtime deployments, distributed telemetry, and defense-in-depth security posture",
    },
    {
        "domain": "Data Engineering & BI",
        "triggers": ["data analyst", "data engineer", "etl", "elt", "spark", "airflow", "snowflake", "bigquery", "power bi", "tableau", "pandas", "sql", "warehouse"],
        "skills": ["SQL", "Python", "Pandas", "dbt", "Apache Spark", "Airflow", "Power BI", "Tableau", "Data Modeling", "Snowflake/BigQuery"],
        "variants": ["Analytics Engineer", "Senior BI & Data Strategist", "Streaming Data Pipeline Engineer"],
        "focus": "governed analytical warehouses, automated data quality checks, executive KPI telemetry, and scalable batch/streaming pipelines",
    },
]


def detect_provider_from_key(api_key: str) -> str:
    """Infer AI provider from standard API key prefixes."""
    k = api_key.strip()
    if k.startswith("AIza"):
        return "gemini"
    if k.startswith("sk-ant-"):
        return "anthropic"
    if k.startswith("gsk_"):
        return "groq"
    if k.startswith("sk-or-"):
        return "openrouter"
    if k.startswith("sk-"):
        return "openai"
    return "gemini"


def resolve_ai_credentials(
    provider: Optional[str] = None,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
) -> tuple[Optional[str], Optional[str], Optional[str]]:
    """Resolve (provider, api_key, base_url) from request overrides or environment variables."""
    clean_key = (api_key or "").strip()
    if clean_key and clean_key != "your_key_here":
        resolved_provider = (provider or "").strip().lower()
        if not resolved_provider or resolved_provider == "auto":
            resolved_provider = detect_provider_from_key(clean_key)
        return resolved_provider, clean_key, (base_url or "").strip() or None

    # Check explicit requested provider in env first
    req_prov = (provider or "").strip().lower()
    if req_prov and req_prov in ENV_KEY_MAP:
        env_val = os.getenv(ENV_KEY_MAP[req_prov], "").strip()
        if env_val and env_val != "your_key_here":
            return req_prov, env_val, None

    # Otherwise scan all supported env keys in priority order
    for prov, env_name in ENV_KEY_MAP.items():
        env_val = os.getenv(env_name, "").strip()
        if env_val and env_val != "your_key_here":
            return prov, env_val, None

    custom_key = os.getenv("CUSTOM_AI_API_KEY", "").strip()
    custom_url = os.getenv("CUSTOM_AI_BASE_URL", "").strip()
    if custom_key and custom_url:
        return "custom", custom_key, custom_url

    return None, None, None


def get_configured_providers_summary() -> list[str]:
    """Return names of AI providers currently configured via environment variables."""
    configured = [
        prov for prov, env_name in ENV_KEY_MAP.items()
        if os.getenv(env_name, "").strip() not in {"", "your_key_here"}
    ]
    if os.getenv("CUSTOM_AI_BASE_URL", "").strip():
        configured.append("custom")
    return configured


def _strip_json_fences(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _post_json(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float = 28.0) -> dict[str, Any]:
    """POST JSON using httpx when available, falling back to stdlib urllib."""
    if httpx is not None:
        with httpx.Client(timeout=timeout) as client:
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            return resp.json()
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def call_ai_json(
    system_prompt: str,
    user_prompt: str,
    provider: Optional[str] = None,
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
    base_url: Optional[str] = None,
    response_schema: Any = None,
) -> tuple[dict[str, Any], str]:
    """
    Call the active AI provider (Gemini, OpenAI, Anthropic, Groq, OpenRouter, Mistral, or Custom)
    and return (parsed_json_dict, engine_label).
    """
    prov, key, custom_url = resolve_ai_credentials(provider, api_key, base_url)
    if not prov or not key:
        raise RuntimeError("No AI API key configured")

    chosen_model = (model_name or "").strip() or DEFAULT_MODELS.get(prov, "gpt-4o-mini")

    if prov == "gemini":
        if genai is None or types is None:
            endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{chosen_model}:generateContent?key={key}"
            body = {
                "contents": [{"parts": [{"text": user_prompt}]}],
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "generationConfig": {"responseMimeType": "application/json", "temperature": 0.2},
            }
            data = _post_json(endpoint, {"Content-Type": "application/json"}, body)
            raw = data["candidates"][0]["content"]["parts"][0]["text"]
            return json.loads(_strip_json_fences(raw)), f"Gemini ({chosen_model})"
        client = genai.Client(api_key=key)
        cfg = types.GenerateContentConfig(
            system_instruction=system_prompt,
            response_mime_type="application/json",
            temperature=0.2,
        )
        if response_schema is not None:
            cfg.response_schema = response_schema
        resp = client.models.generate_content(
            model=chosen_model,
            contents=user_prompt,
            config=cfg,
        )
        if not resp.text:
            raise RuntimeError("Empty Gemini response")
        return json.loads(_strip_json_fences(resp.text)), f"Gemini ({chosen_model})"

    if prov == "anthropic":
        headers = {
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        payload = {
            "model": chosen_model,
            "max_tokens": 2048,
            "temperature": 0.2,
            "system": f"{system_prompt}\nReturn ONLY valid JSON with no markdown commentary.",
            "messages": [{"role": "user", "content": user_prompt}],
        }
        data = _post_json("https://api.anthropic.com/v1/messages", headers, payload)
        raw = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
        return json.loads(_strip_json_fences(raw)), f"Claude ({chosen_model})"

    # OpenAI-compatible path (OpenAI, Groq, OpenRouter, Mistral, Custom)
    endpoint = custom_url or OPENAI_COMPAT_URLS.get(prov)
    if not endpoint:
        raise ValueError(f"Unsupported AI provider '{prov}'")
    if prov == "custom" and not endpoint.rstrip("/").endswith("/chat/completions"):
        endpoint = endpoint.rstrip("/") + "/chat/completions"

    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }
    if prov == "openrouter":
        headers["HTTP-Referer"] = "https://cognivue.ai"
        headers["X-Title"] = "Cognivue AI"

    body: dict[str, Any] = {
        "model": chosen_model,
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": f"{system_prompt}\nOutput strictly valid JSON."},
            {"role": "user", "content": user_prompt},
        ],
    }
    if prov in {"openai", "groq"}:
        body["response_format"] = {"type": "json_object"}

    data = _post_json(endpoint, headers, body)
    raw = data["choices"][0]["message"]["content"]
    return json.loads(_strip_json_fences(raw)), f"{prov.capitalize()} ({chosen_model})"


def call_vision_ocr(
    image_png_list: list[bytes],
    file_name: str,
    provider: Optional[str] = None,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
) -> tuple[str, str]:
    """
    Extract clean resume text from scanned/image PDF page PNGs using any Vision-capable AI provider.
    Returns (extracted_text, engine_label).
    """
    prov, key, custom_url = resolve_ai_credentials(provider, api_key, base_url)
    if not prov or not key or not image_png_list:
        raise RuntimeError("No Vision-capable AI API key configured for scanned PDF OCR")

    prompt = (
        f"You are an exact document OCR parser for candidate resume '{file_name}'. "
        "Transcribe ALL text visible in these resume pages cleanly, preserving headings (SUMMARY, EXPERIENCE, SKILLS, EDUCATION), "
        "bullet points, company names, dates, metrics, and contact details. Return plain text only."
    )

    if prov == "gemini":
        if genai is None or types is None:
            endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{DEFAULT_MODELS['gemini']}:generateContent?key={key}"
            parts_json: list[dict[str, Any]] = [{"text": prompt}]
            for img_bytes in image_png_list[:3]:
                parts_json.append({"inlineData": {"mimeType": "image/png", "data": base64.b64encode(img_bytes).decode("ascii")}})
            data = _post_json(endpoint, {"Content-Type": "application/json"}, {"contents": [{"parts": parts_json}], "generationConfig": {"temperature": 0.0}}, timeout=35.0)
            return data["candidates"][0]["content"]["parts"][0]["text"].strip(), f"Gemini Vision ({DEFAULT_MODELS['gemini']})"
        client = genai.Client(api_key=key)
        parts: list[Any] = [prompt]
        for img_bytes in image_png_list[:3]:
            parts.append(types.Part.from_bytes(data=img_bytes, mime_type="image/png"))
        resp = client.models.generate_content(
            model=DEFAULT_MODELS["gemini"],
            contents=parts,
            config=types.GenerateContentConfig(temperature=0.0),
        )
        return (resp.text or "").strip(), f"Gemini Vision ({DEFAULT_MODELS['gemini']})"

    if prov == "anthropic":
        content_blocks: list[dict[str, Any]] = []
        for img_bytes in image_png_list[:3]:
            content_blocks.append({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": base64.b64encode(img_bytes).decode("ascii"),
                },
            })
        content_blocks.append({"type": "text", "text": prompt})
        data = _post_json(
            "https://api.anthropic.com/v1/messages",
            {"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
            {"model": DEFAULT_MODELS["anthropic"], "max_tokens": 3000, "messages": [{"role": "user", "content": content_blocks}]},
            timeout=35.0,
        )
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
        return text.strip(), f"Claude Vision ({DEFAULT_MODELS['anthropic']})"

    # OpenAI / Groq Vision / OpenRouter / Custom Vision
    endpoint = custom_url or OPENAI_COMPAT_URLS.get(prov)
    if not endpoint:
        raise RuntimeError(f"Vision OCR not configured for provider '{prov}'")
    model = DEFAULT_MODELS["groq_vision"] if prov == "groq" else DEFAULT_MODELS.get(prov, "gpt-4o-mini")
    content_arr: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for img_bytes in image_png_list[:3]:
        b64 = base64.b64encode(img_bytes).decode("ascii")
        content_arr.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})

    data = _post_json(
        endpoint,
        {"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        {"model": model, "temperature": 0.0, "messages": [{"role": "user", "content": content_arr}]},
        timeout=35.0,
    )
    return data["choices"][0]["message"]["content"].strip(), f"{prov.capitalize()} Vision ({model})"


# =============================================================================
# ZERO-KEY GENERATIVE FALLBACKS (DYNAMIC SEARCH & AUTO-FILL JD)
# =============================================================================

def _match_clusters(query: str) -> list[dict[str, Any]]:
    q_lower = query.lower()
    scored: list[tuple[int, dict[str, Any]]] = []
    for cluster in DOMAIN_CLUSTERS:
        hits = sum(2 if trig in q_lower else 0 for trig in cluster["triggers"])
        # Partial token boost
        for tok in re.findall(r"[a-z0-9+#]+", q_lower):
            if len(tok) > 2 and any(tok in s.lower() for s in cluster["skills"] + cluster["triggers"]):
                hits += 1
        if hits > 0:
            scored.append((hits, cluster))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [c for _, c in scored]


def _extract_query_skills(query: str) -> list[str]:
    stop = {"senior", "junior", "lead", "staff", "principal", "engineer", "developer", "programmer", "analyst", "researcher", "manager", "specialist", "architect", "and", "for", "with", "the", "embedded", "firmware", "clinical", "growth", "product", "game", "behavior", "tree"}
    tokens = re.findall(r"[A-Za-z0-9+#./-]+", query)
    inferred = []
    for tok in tokens:
        clean = tok.strip(".,-/")
        if len(clean) >= 2 and clean.lower() not in stop:
            inferred.append(clean if any(c.isupper() for c in clean) else clean.title())
    return inferred


def generate_search_suggestions_fallback(query: str) -> dict[str, Any]:
    """Synthesize dynamic role suggestions, variants, and skills for ANY arbitrary role query."""
    t0 = time.perf_counter()
    clean_q = re.sub(r"\s+", " ", query).strip()
    if not clean_q:
        return {"suggestions": [], "engine": "Web AI Semantic Synthesizer", "latencyMs": 0.5}

    title_q = clean_q if any(c.isupper() for c in clean_q) else clean_q.title()
    matched = _match_clusters(clean_q)
    primary = matched[0] if matched else DOMAIN_CLUSTERS[4]
    secondary = matched[1] if len(matched) > 1 else None

    q_skills = _extract_query_skills(clean_q)
    merged_skills: list[str] = []
    for s in primary["skills"] + q_skills + (secondary["skills"][:3] if secondary else []):
        if not any(existing.lower() == s.lower() for existing in merged_skills):
            merged_skills.append(s)

    suggestions = [
        {
            "title": title_q,
            "domain": primary["domain"],
            "relatedVariants": primary["variants"],
            "inferredSkills": merged_skills[:8],
            "summary": f"Core track focused on {primary['focus']}.",
        },
        {
            "title": f"Senior {title_q}" if not title_q.lower().startswith(("senior", "lead", "principal")) else f"Principal {title_q}",
            "domain": primary["domain"],
            "relatedVariants": [f"Lead {title_q}", f"{title_q} Architect"],
            "inferredSkills": (merged_skills[:6] + ["System Design", "Technical Leadership"])[:8],
            "summary": f"Senior leadership & architecture track for {title_q}.",
        },
        {
            "title": primary["variants"][0],
            "domain": primary["domain"],
            "relatedVariants": primary["variants"][1:],
            "inferredSkills": primary["skills"][:7],
            "summary": f"Adjacent specialization within {primary['domain']}.",
        },
    ]

    if secondary:
        suggestions.append({
            "title": f"{title_q} ({secondary['domain'].split('&')[0].strip()})",
            "domain": f"{primary['domain']} × {secondary['domain']}",
            "relatedVariants": secondary["variants"][:2],
            "inferredSkills": (q_skills + primary["skills"][:4] + secondary["skills"][:4])[:8],
            "summary": f"Cross-functional hybrid role combining {primary['domain']} and {secondary['domain']}.",
        })

    return {
        "suggestions": suggestions,
        "engine": "Built-in Semantic Synthesizer (No API Key)",
        "latencyMs": round((time.perf_counter() - t0) * 1000, 2),
    }


def generate_jd_autofill_fallback(role_title: str, context_hint: str = "") -> dict[str, Any]:
    """Generate a realistic, structured Job Description, skills, and weights for any role prompt."""
    t0 = time.perf_counter()
    clean_title = re.sub(r"\s+", " ", role_title).strip() or "Software & AI Engineer"
    display_title = clean_title if any(c.isupper() for c in clean_title) else clean_title.title()
    combined = f"{clean_title} {context_hint}".strip()

    matched = _match_clusters(combined)
    primary = matched[0] if matched else DOMAIN_CLUSTERS[4]
    secondary = matched[1] if len(matched) > 1 else None

    q_skills = _extract_query_skills(combined)
    skills: list[str] = []
    for s in primary["skills"] + q_skills + (secondary["skills"][:2] if secondary else []):
        if not any(existing.lower() == s.lower() for existing in skills):
            skills.append(s)
    skills = skills[:8]

    is_senior = bool(re.search(r"\b(senior|lead|staff|principal|architect)\b", combined, re.I))
    is_research = bool(re.search(r"\b(research|scientist|clinical|phd|nlp|biomedical)\b", combined, re.I))
    yrs_req = "4+ years" if is_senior else "2+ years"
    edu_req = (
        "M.S. / Ph.D. or equivalent research track record in Computer Science, Computational Linguistics, or quantitative field."
        if is_research
        else "B.Tech / B.S. in Computer Science, Engineering, or equivalent practical production experience."
    )

    weights = (
        {"skills": 45, "experience": 35, "education": 20, "exp": 55}
        if is_research
        else {"skills": 50, "experience": 40, "education": 10, "exp": 50}
        if is_senior
        else {"skills": 55, "experience": 30, "education": 15, "exp": 45}
    )

    jd_text = f"""We are seeking a {display_title} to join our core {primary['domain']} group and drive {primary['focus']}.

Responsibilities:
- Architect, implement, and ship production solutions leveraging {', '.join(skills[:4])}.
- Own end-to-end reliability, latency optimization, and measurable quality benchmarks across core workflows.
- Partner closely with cross-functional engineering, product, and domain leads from design review through deployment.
- Establish automated validation, observability, and reproducible documentation standards.

Requirements:
- {yrs_req} of hands-on experience in {display_title} or closely related {primary['domain']} roles.
- Demonstrated mastery of {', '.join(skills[:5])}.
- {edu_req}"""

    return {
        "jdTitle": display_title,
        "jdText": jd_text,
        "prioritySkills": skills,
        "weights": weights,
        "domain": primary["domain"],
        "engine": "Built-in Semantic JD Synthesizer (No API Key)",
        "latencyMs": round((time.perf_counter() - t0) * 1000, 2),
    }


def compute_xai_telemetry(
    result: dict[str, Any],
    target_skills: list[str],
    source_type: str = "TEXT",
    word_count: int = 250,
) -> dict[str, Any]:
    """
    Compute Explainable AI (XAI) telemetry, multi-axis radar metrics,
    ranked score drivers, and skill-graph node weights for a screened candidate.
    """
    overall = int(result.get("overallScore", 0))
    skills_sc = int(result.get("skillsScore", 0))
    exp_sc = int(result.get("experienceScore", 0))
    align_sc = int(result.get("roleAlignmentScore", 0))
    matched = result.get("matchedSkills", []) or []
    missing = result.get("missingSkills", []) or []
    bonus = result.get("bonusSkills", []) or []
    phrases = result.get("keyExperiencePhrases", []) or []
    tfidf = float(result.get("tfidfSimilarity", 0.35) or 0.35)

    # Confidence & Risk level
    extraction_integrity = 96 if word_count >= 120 else 78 if word_count >= 50 else 58
    if "Vision OCR" in source_type:
        extraction_integrity = max(extraction_integrity - 4, 72)
    signal_coverage = min(98, 55 + len(matched) * 5 + len(phrases) * 6)
    scoring_consistency = max(62, min(97, round(100 - abs(skills_sc - align_sc) * 0.35)))
    confidence = round((extraction_integrity * 0.35) + (signal_coverage * 0.35) + (scoring_consistency * 0.30))

    if overall >= 75 and len(missing) <= 2:
        risk_level = "Low Risk • Strong Fit"
        risk_tone = "emerald"
    elif overall >= 55:
        risk_level = "Moderate Risk • Partial Fit"
        risk_tone = "amber"
    else:
        risk_level = "High Risk • Skill Gap"
        risk_tone = "rose"

    # 5-Axis Capability Radar Dimensions
    radar = {
        "technicalDepth": max(20, min(99, round(skills_sc * 0.75 + min(len(bonus), 5) * 5))),
        "domainFit": max(20, min(99, round(align_sc * 0.7 + overall * 0.3))),
        "projectExecution": max(25, min(99, round(52 + len(phrases) * 14 + exp_sc * 0.15))),
        "toolingBreadth": max(25, min(99, round(40 + (len(matched) + len(bonus)) * 6.5))),
        "roleAlignment": max(20, min(99, align_sc)),
    }

    # Feature Importance / Score Drivers (Positive & Negative Attribution)
    total_req = max(1, len(target_skills) or (len(matched) + len(missing)))
    drivers: list[dict[str, Any]] = []
    drivers.append({
        "label": f"Required Skill Coverage ({len(matched)}/{total_req})",
        "impact": round((skills_sc - 50) * 0.42),
        "signal": ", ".join(matched[:4]) if matched else "None matched",
    })
    drivers.append({
        "label": "Semantic JD Alignment (TF-IDF / LLM)",
        "impact": round((align_sc - 50) * 0.32),
        "signal": f"Similarity index {round(tfidf, 2)}",
    })
    drivers.append({
        "label": f"Experience Tenure ({result.get('yearsExperience', '1 yr')})",
        "impact": round((exp_sc - 55) * 0.28),
        "signal": "Role seniority & duration match",
    })
    if phrases:
        drivers.append({
            "label": f"Quantified Impact Evidence ({len(phrases)} highlights)",
            "impact": min(14, len(phrases) * 4),
            "signal": phrases[0][:55] + ("..." if len(phrases[0]) > 55 else ""),
        })
    if bonus:
        drivers.append({
            "label": f"Adjacent / Transferable Tech ({len(bonus)} bonus)",
            "impact": min(10, len(bonus) * 2),
            "signal": ", ".join(bonus[:3]),
        })
    if missing:
        drivers.append({
            "label": f"Unmet Must-Have Gaps ({len(missing)})",
            "impact": -min(22, len(missing) * 4),
            "signal": ", ".join(missing[:3]),
        })

    drivers.sort(key=lambda d: abs(d["impact"]), reverse=True)

    return {
        "confidenceScore": confidence,
        "riskLevel": risk_level,
        "riskTone": risk_tone,
        "radarDimensions": radar,
        "scoreDrivers": drivers[:6],
        "reliabilityMetrics": {
            "extractionIntegrity": extraction_integrity,
            "signalCoverage": signal_coverage,
            "scoringConsistency": scoring_consistency,
        },
    }
