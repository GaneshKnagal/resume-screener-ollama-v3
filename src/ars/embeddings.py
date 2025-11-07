import requests, numpy as np
from .config import settings

def embed_text(text: str) -> list[float]:
    base = settings.ollama_url.rstrip('/')
    url = base + '/api/embeddings'
    payload = {'model': settings.embed_model, 'prompt': text}
    r = requests.post(url, json=payload, timeout=60)
    r.raise_for_status()
    data = r.json()
    vec = data.get('embedding') or data.get('embeddings')
    if isinstance(vec, list) and vec and isinstance(vec[0], list):
        vec = vec[0]
    if not isinstance(vec, list):
        raise RuntimeError('Embedding response missing vector')
    return vec

def normalize(v: list[float]) -> list[float]:
    a = np.asarray(v, dtype=np.float32)
    n = float(np.linalg.norm(a) + 1e-12)
    return (a / n).tolist()

def cosine(a: list[float], b: list[float]) -> float:
    if not a or not b: return 0.0
    va = np.asarray(a, dtype=np.float32); vb = np.asarray(b, dtype=np.float32)
    na = float(np.linalg.norm(va) + 1e-12); nb = float(np.linalg.norm(vb) + 1e-12)
    return float((va @ vb) / (na * nb))
