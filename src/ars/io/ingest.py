import os
from pdfminer.high_level import extract_text as pdf_text

def _read_txt(path: str) -> str:
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        return f.read()

def _read_pdf(path: str) -> str:
    return pdf_text(path) or ''

def _read_docx(path: str) -> str:
    import docx
    d = docx.Document(path)
    return '\n'.join(p.text for p in d.paragraphs)

def extract_text(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext in ('', '.txt'):
        return _read_txt(path)
    elif ext == '.pdf':
        return _read_pdf(path)
    elif ext == '.docx':
        return _read_docx(path)
    else:
        raise RuntimeError(f'Unsupported file type: {ext}')
