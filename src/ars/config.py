from pydantic_settings import BaseSettings
from pydantic import Field

class Settings(BaseSettings):
    ollama_url: str = Field(default='http://127.0.0.1:11434')
    llm_model: str = Field(default='mistral:instruct')
    embed_model: str = Field(default='jina/jina-embeddings-v2-base-en')
    temperature: float = Field(default=0.1)
    num_ctx: int = Field(default=4096)
    num_predict: int = Field(default=512)
    max_analysis_chars: int = Field(default=20000)
    jd_dir: str = Field(default='data/jds')
    resumes_dir: str = Field(default='data/resumes')
    keep_top_pct: float = Field(default=0.30)
    feedback_path: str = Field(default='data/feedback/feedback.jsonl')
    feedback_max_samples: int = Field(default=6)

settings = Settings()
