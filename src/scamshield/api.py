"""FastAPI service: POST a message, get a verdict with plain-language reasons. GET / serves a small web page."""
from __future__ import annotations

import os
import pickle
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

ARTIFACT = Path(os.environ.get("SCAMSHIELD_MODEL", "artifacts/scam_shield.pkl"))
app = FastAPI(title="Scam Shield", version="0.1.0")


class CheckRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


@lru_cache(maxsize=1)
def get_model():
    if not ARTIFACT.exists():
        raise HTTPException(503, "Model not trained yet. Run `make train` first.")
    with open(ARTIFACT, "rb") as f:
        return pickle.load(f)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": ARTIFACT.exists()}


@app.post("/check")
def check(req: CheckRequest):
    return get_model().explain(req.text)


PAGE = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Scam Shield</title><style>body{font-family:system-ui,sans-serif;max-width:640px;margin:40px auto;padding:0 16px}
textarea{width:100%;height:120px;font:inherit}button{padding:8px 16px;margin-top:8px}#out{margin-top:16px;padding:12px;border-radius:8px}
.bad{background:#fde8e8}.ok{background:#e6f4ea}</style></head><body>
<h1>Scam Shield</h1><p>Paste a text message you are not sure about.</p>
<textarea id="t" placeholder="e.g. URGENT! You have won a 2,000 prize. Call 09061701461 now"></textarea><br>
<button onclick="go()">Check message</button><div id="out"></div>
<script>
async function go(){const r=await fetch('/check',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text:document.getElementById('t').value})});
const j=await r.json();const o=document.getElementById('out');
if(!r.ok){o.className='';o.textContent=j.detail||'Error';return}
o.className=j.is_scam?'bad':'ok';
o.innerHTML=(j.is_scam?'<b>Likely scam or spam</b>':'<b>Looks genuine</b>')+' ('+Math.round(j.scam_probability*100)+'% scam score)'+
(j.reasons.length?'<ul>'+j.reasons.map(x=>'<li>'+x+'</li>').join('')+'</ul>':'');}
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def home():
    return PAGE
