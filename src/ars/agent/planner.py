import json
import requests
from typing import List, Dict, Any
from ..config import settings

# === System prompts ===

ANALYZE_SYS = (
    "You are an expert resume analyst for hiring. "
    "Analyze the resume text and the job description text. "
    "Return STRICT JSON with keys: "
    "  key_experience (list[str]), "
    "  skills_evidence (list[object] where each object = {skill: string, evidence: string quoted from resume}), "
    "  conflicts (list[str]), "
    "  risk_factors (list[str]). "
    "Rules: Only include a skill if you can quote an exact phrase/sentence from the resume that supports it. "
    "No invented tools/skills. No commentary outside JSON."
)

DECIDE_SYS = (
    "You are the final decision agent. Using the analysis (with evidence-backed skills), the JD text, "
    "and a small, time-decayed, label-aware sample of HUMAN feedback, return STRICT JSON only: "
    "{overall: float, axes: {skills: float, experience: float, education: float, domain: float, extras: float}, "
    "ci: [float, float], reasoning: string}. "
    "Heavily weight skills that include direct quoted evidence from the resume; do not credit skills without evidence. "
    "Evidence-first; quote spans; penalize conflicts; widen CI when uncertain; avoid overfitting."
)

# === Ollama chat helper ===

def _chat(messages: List[Dict[str, Any]]) -> Dict[str, Any]:
    base = settings.ollama_url.rstrip('/')
    url = base + '/api/chat'
    payload = {
        "model": settings.llm_model,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": settings.temperature,
            "num_ctx": settings.num_ctx,
            "num_predict": settings.num_predict,
            "keep_alive": "5m",
        },
    }
    r = requests.post(url, json=payload, timeout=60)
    r.raise_for_status()
    return r.json()

# === Utilities ===

def _truncate(txt: str, n: int) -> str:
    """
    If text length > n, keep head 70% + tail 30% with an ellipsis.
    Otherwise, return full text.
    """
    if len(txt) <= n:
        return txt
    head = int(n * 0.7)
    tail = n - head
    return txt[:head] + "\n...[truncated]...\n" + txt[-tail:]

def _coax_json(messages: List[Dict[str, str]], got: str, expect_hint: str) -> Dict[str, Any]:
    """
    If the model returns non-JSON, ask it again to provide ONLY valid JSON,
    using its last answer as context.
    """
    messages = list(messages)
    messages.append({"role": "assistant", "content": got})
    messages.append({"role": "user", "content": f"Return ONLY valid JSON for: {expect_hint}"})
    out = _chat(messages)
    content = out.get("message", {}).get("content", "").strip()
    return json.loads(content)

# === Public API ===

def analyze(resume_text: str, jd_text: str) -> Dict[str, Any]:
    """
    Step 1: Evidence-based analysis (no hallucinated skills).
    Returns dict with:
      - key_experience: list[str]
      - skills_evidence: list[{skill, evidence}]
      - conflicts: list[str]
      - risk_factors: list[str]
    """
    messages = [
        {"role": "system", "content": ANALYZE_SYS},
        {"role": "user", "content": json.dumps({
            "jd_text": jd_text,
            "resume_text": _truncate(resume_text, settings.max_analysis_chars)  # only truncates if needed
        })}
    ]
    out = _chat(messages)
    content = out.get("message", {}).get("content", "").strip()

    try:
        data = json.loads(content)
    except Exception:
        data = _coax_json(messages, content, "key_experience, skills_evidence, conflicts, risk_factors")

    # Required keys
    for k in ("key_experience", "skills_evidence", "conflicts", "risk_factors"):
        if k not in data:
            raise ValueError(f"Analyze missing key: {k}")

    # Hard-check: skills_evidence list of {skill, evidence}
    se = data.get("skills_evidence", [])
    if not isinstance(se, list) or any(
        not isinstance(item, dict) or "skill" not in item or "evidence" not in item
        for item in se
    ):
        raise ValueError("Analyze: 'skills_evidence' must be a list of objects {skill, evidence}")

    return data

def decide(resume_text: str, jd_text: str, analysis: Dict[str, Any], feedback_items: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Step 2: Final decision using analysis + JD + selected feedback.
    Expected LLM JSON:
      - overall: float
      - axes: {skills, experience, education, domain, extras}
      - ci: [low, high]
      - reasoning: string
    """
    messages = [
        {"role": "system", "content": DECIDE_SYS},
        {"role": "user", "content": json.dumps({
            "jd_text": jd_text,
            "resume_text": _truncate(resume_text, settings.max_analysis_chars),
            "analysis": analysis,
            "feedback_sample": feedback_items  # [{'label': 'approve|reject|note', 'feedback_text': '...'}]
        })}
    ]
    out = _chat(messages)
    content = out.get("message", {}).get("content", "").strip()

    try:
        data = json.loads(content)
    except Exception:
        data = _coax_json(messages, content, "overall, axes, ci, reasoning")

    for k in ("overall", "axes", "ci", "reasoning"):
        if k not in data:
            raise ValueError(f"Decide missing key: {k}")

    if not isinstance(data["axes"], dict):
        raise ValueError("Decide: 'axes' must be an object")

    ci = data["ci"]
    if not (isinstance(ci, list) and len(ci) == 2):
        raise ValueError("Decide: 'ci' must be a 2-element list [low, high]")

    return data
