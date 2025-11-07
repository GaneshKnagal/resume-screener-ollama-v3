import os, json, time
from typing import List, Dict, Any, Literal
from ..embeddings import embed_text, normalize

Label = Literal['approve','reject','note']

def _ensure(path: str):
    d = os.path.dirname(path)
    if d and not os.path.exists(d): os.makedirs(d, exist_ok=True)

def add_feedback(path: str, jd_id: str, candidate: str, label: Label, feedback_text: str):
    if label not in ('approve','reject','note'):
        raise ValueError('label must be one of: approve | reject | note')
    _ensure(path)
    vec = normalize(embed_text(feedback_text))
    rec = {'ts': time.time(), 'jd_id': jd_id, 'candidate': candidate, 'label': label, 'feedback_text': feedback_text, 'embedding': vec}
    with open(path, 'a', encoding='utf-8') as f: f.write(json.dumps(rec, ensure_ascii=False)+'\n')

def _read_all(path: str) -> List[Dict[str, Any]]:
    if not os.path.exists(path): return []
    out=[]
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line=line.strip()
            if not line: continue
            try: out.append(json.loads(line))
            except: pass
    return out

def feedback_for_jd(path: str, jd_id: str) -> List[Dict[str, Any]]:
    return [it for it in _read_all(path) if it.get('jd_id')==jd_id and isinstance(it.get('embedding'), list)]
