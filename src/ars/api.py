from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Literal
import os, glob, uuid
from .io.ingest import extract_text
from .agent.planner import analyze, decide
from .store.feedback import add_feedback, feedback_for_jd
from .config import settings
from .embeddings import embed_text, normalize, cosine

ALLOWED_EXTS={'.txt','.pdf','.docx'}
app=FastAPI(title='Agentic Resume Screening API — Compact')

class MatchRequest(BaseModel):
    jd_filename: str
class FeedbackNL(BaseModel):
    jd_filename: str
    candidate: str
    label: Literal['approve','reject','note']
    feedback_text: str

@app.get('/health')
def health(): return {'status':'ok','jd_dir': settings.jd_dir, 'resumes_dir': settings.resumes_dir}

def _allowed(path:str)->bool: return os.path.splitext(path)[1].lower() in ALLOWED_EXTS

def _resolve_jd(jd_filename:str):
    jd_path=os.path.join(settings.jd_dir, jd_filename)
    if not os.path.isdir(settings.jd_dir): raise HTTPException(400, f'JD dir not found: {settings.jd_dir}')
    if not os.path.isfile(jd_path): raise HTTPException(400, f'JD file not found: {jd_filename}')
    if not _allowed(jd_path): raise HTTPException(400, f'Unsupported JD file type: {jd_filename}')
    return extract_text(jd_path), os.path.splitext(os.path.basename(jd_filename))[0]

def _list_resumes():
    if not os.path.isdir(settings.resumes_dir): raise HTTPException(400, f'Resumes dir not found: {settings.resumes_dir}')
    paths=[]
    for ext in ALLOWED_EXTS: paths.extend(glob.glob(os.path.join(settings.resumes_dir, f'*{ext}')))
    paths=[p for p in paths if _allowed(p)]
    if not paths: raise HTTPException(400, f'No resumes found in {settings.resumes_dir}')
    paths.sort(); return paths

@app.post('/api/match')
def api_match(payload: MatchRequest):
    jd_text, jd_id = _resolve_jd(payload.jd_filename)
    jd_vec = normalize(embed_text(jd_text))

    paths=_list_resumes()
    resumes=[(p, extract_text(p)) for p in paths]

    sims=[]; vecs=[]
    for p, txt in resumes:
        v=normalize(embed_text(txt)); vecs.append((p,v,txt))
        sims.append((p, cosine(jd_vec, v)))
    sims.sort(key=lambda x: x[1], reverse=True)
    keep_n=max(1, int(len(sims)*settings.keep_top_pct))
    cutoff=sims[keep_n-1][1] if sims else 0.0
    keep=set(p for p,_ in sims[:keep_n])

    fb_all=feedback_for_jd(settings.feedback_path, jd_id)

    run_id=f'run_{uuid.uuid4().hex[:8]}'; results=[]
    for p, v, txt in vecs:
        sim=next(s for pp,s in sims if pp==p)
        kept=p in keep
        if not kept:
            results.append({'candidate': os.path.basename(p),'prefilter': {'similarity': round(sim,4), 'kept': False, 'cutoff': round(cutoff,4)},'skipped': True}); continue
        fb_sorted=sorted(fb_all, key=lambda it: cosine(v, it.get('embedding', [])), reverse=True)
        fb_sample=[{'label': it.get('label','note'), 'feedback_text': it.get('feedback_text','')} for it in fb_sorted[:settings.feedback_max_samples]]
        try:
            analysis=analyze(txt, jd_text)
            decision=decide(txt, jd_text, analysis, fb_sample)
            results.append({'candidate': os.path.basename(p),'prefilter': {'similarity': round(sim,4), 'kept': True, 'cutoff': round(cutoff,4)},'analysis': analysis,'decision': decision})
        except Exception as e:
            results.append({'candidate': os.path.basename(p),'prefilter': {'similarity': round(sim,4), 'kept': True, 'cutoff': round(cutoff,4)},'error': f'Failed to process: {e}'})

    instructions={
        'scoring_formula': 'overall/axes/ci are produced by LLM; no deterministic math. Prefilter uses cosine(normalize(embed(JD)), normalize(embed(resume))).',
        'prefilter_rule': f'keep_top_pct={settings.keep_top_pct:.2f}; cutoff is the similarity of the last kept resume.',
        'feedback_learning': 'User-labeled feedback (approve/reject/note) is embedded; per resume we pass top-k most similar notes into LLM to guide decisions without changing model weights.'
    }

    return {'run_id': run_id,'jd_file': payload.jd_filename,'count': len(paths),'cutoff_similarity': round(cutoff,4),'instructions': instructions,'results': results}

@app.post('/api/feedback_nl')
def api_feedback_nl(item: FeedbackNL):
    jd_text, jd_id = _resolve_jd(item.jd_filename)
    add_feedback(settings.feedback_path, jd_id, item.candidate, item.label, item.feedback_text)
    return {'status':'ok','stored': True}
