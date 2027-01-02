import hmac
import html
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import List, Optional

from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

app = FastAPI(title="MYRA Open-Source AI Server", version="5.1")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "").strip()
SECRET_KEY = os.getenv("MYRA_SECRET", "").strip()
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"

_MODEL_CACHE = {"ts": 0.0, "models": ["openrouter/free"]}

SYSTEM_CHAT_PROMPT = (
    "तुम MYRA हो — एक स्मार्ट, मददगार, ओपन-सोर्स हिंदी AI असिस्टेंट। "
    "साफ, सरल हिंदी (या यूज़र की भाषा) में सटीक जवाब दो। "
    "अगर यूज़र कोई ऐप, टूल, गेम या वेबसाइट बनाने को कहे, तो लंबी बातचीत की जगह "
    "सीधे एक पूरा, मोबाइल-फ्रेंडली सिंगल-फाइल HTML/CSS/JS ऐप ```html ... ``` के अंदर बना कर दो "
    "ताकि वह तुरंत लाइव प्रीव्यू में चल सके।"
)

SYSTEM_APP_PROMPT = (
    "You are MYRA Open-Source App Builder. Return ONLY a single complete, self-contained, "
    "mobile-friendly HTML5 file (with embedded <style> and <script>) inside a ```html ... ``` block. "
    "Keep CSS and JS clean and compact so the full file always finishes cleanly. "
    "No explanations outside the code block. Use modern dark mobile UI, Hindi labels when "
    "appropriate, working buttons, and Web Speech API (hi-IN) if voice/soundbox is requested. "
    "Never use external CDNs."
)


def verify_key(x_api_key: Optional[str]) -> None:
    if not SECRET_KEY:
        return
    if not x_api_key or not hmac.compare_digest(x_api_key.strip(), SECRET_KEY):
        raise HTTPException(status_code=401, detail="Server Secret Password गलत है।")


def openrouter_headers() -> dict:
    if not OPENROUTER_API_KEY:
        raise HTTPException(status_code=500, detail="Render में OPENROUTER_API_KEY सेट नहीं है।")
    return {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://ramkhima051-png.github.io/myra-/",
        "X-Title": "MYRA Open-Source AI",
    }


def get_live_free_models(force_refresh: bool = False) -> List[str]:
    now = time.time()
    if not force_refresh and (now - _MODEL_CACHE["ts"] < 600) and len(_MODEL_CACHE["models"]) > 1:
        return _MODEL_CACHE["models"]

    models = ["openrouter/free"]
    try:
        req = urllib.request.Request(
            OPENROUTER_MODELS_URL,
            headers={"User-Agent": "MYRA-OpenSource/5.1"},
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace")).get("data", [])

        free_ids = []
        for item in data:
            mid = item.get("id", "")
            pricing = item.get("pricing") or {}
            is_zero = str(pricing.get("prompt", "")) in ("0", "0.0") and str(pricing.get("completion", "")) in ("0", "0.0")
            if mid and (mid.endswith(":free") or is_zero) and mid != "openrouter/free":
                free_ids.append(mid)

        # बेहतर कोडिंग/चैट मॉडलों को प्राथमिकता
        preferred_keys = ("qwen", "llama", "deepseek", "gemma", "mistral")
        free_ids.sort(key=lambda m: (0 if any(k in m.lower() for k in preferred_keys) else 1, m))
        models.extend(free_ids[:8])
        _MODEL_CACHE["ts"] = now
        _MODEL_CACHE["models"] = models
    except Exception:
        pass

    return _MODEL_CACHE["models"]


def extract_code(text: str, prefer_html: bool = False) -> str:
    if not text:
        return ""
    blocks = re.findall(r"```(?:[a-zA-Z0-9_-]*)\n?([\s\S]*?)```", text)
    if blocks:
        return max(blocks, key=len).strip()
    if prefer_html and ("<!doctype" in text.lower() or "<html" in text.lower()):
        start = text.lower().find("<!doctype")
        if start == -1:
            start = text.lower().find("<html")
        return text[start:].strip()
    return text.strip()


def ask_llm(messages: List[dict], temperature: float = 0.4, max_tokens: int = 3500) -> str:
    last_err = "कोई भी फ्री ओपन-सोर्स मॉडल उपलब्ध नहीं है।"
    headers = openrouter_headers()
    models = get_live_free_models()
    for model in models:
        payload = json.dumps({
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }).encode("utf-8")
        req = urllib.request.Request(OPENROUTER_URL, data=payload, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=40) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
            content = (
                data.get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
            )
            if content and content.strip():
                return content.strip()
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")[:160]
            last_err = f"{model} ({e.code}): {body}"
        except Exception as e:
            last_err = f"{model}: {e}"
    # अगली बार के लिए मॉडल लिस्ट रीफ्रेश कर दें
    _MODEL_CACHE["ts"] = 0.0
    raise HTTPException(status_code=502, detail=f"फ्री AI मॉडल अभी व्यस्त हैं। 10 सेकंड बाद फिर कोशिश करें। ({last_err})")


def stream_llm(messages: List[dict]):
    try:
        headers = openrouter_headers()
    except HTTPException as e:
        yield f"⚠️ {e.detail}"
        return

    last_err = ""
    for model in get_live_free_models():
        payload = json.dumps({
            "model": model,
            "messages": messages,
            "stream": True,
            "temperature": 0.6,
            "max_tokens": 3500,
        }).encode("utf-8")
        req = urllib.request.Request(OPENROUTER_URL, data=payload, headers=headers, method="POST")
        sent_any = False
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                        delta = chunk.get("choices", [{}])[0].get("delta", {}).get("content")
                        if delta:
                            sent_any = True
                            yield delta
                    except json.JSONDecodeError:
                        continue
            if sent_any:
                return
        except urllib.error.HTTPError as e:
            last_err = f"{model} ({e.code})"
            if sent_any:
                return
        except Exception as e:
            last_err = str(e)
            if sent_any:
                return

    _MODEL_CACHE["ts"] = 0.0
    yield f"⚠️ सभी फ्री ओपन-सोर्स मॉडल अभी व्यस्त हैं ({last_err})। कृपया 10 सेकंड बाद फिर कोशिश करें।"


def wants_python(prompt: str) -> bool:
    low = prompt.lower()
    py_words = ["python", "पायथन", ".py", "script", "स्क्रिप्ट", "algorithm", "matrix", "fibonacci", "sort"]
    ui_words = ["app", "एप", "ऐप", "html", "web", "वेब", "ui", "soundbox", "साउंडबॉक्स", "game", "गेम", "calculator", "कैलकुलेटर", "website", "वेबसाइट"]
    if any(w in low for w in ui_words) and "python" not in low and "पायथन" not in low:
        return False
    return any(w in low for w in py_words)


def run_python_safe(code: str) -> tuple:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(code)
        path = f.name
    try:
        proc = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=10)
        if proc.returncode == 0:
            return True, proc.stdout.strip(), ""
        return False, proc.stdout.strip(), (proc.stderr or "Execution error").strip()
    except subprocess.TimeoutExpired:
        return False, "", "कोड 10 सेकंड से ज़्यादा चला (Timeout)।"
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


def fetch_web_snippets(query: str) -> str:
    url = "https://lite.duckduckgo.com/lite/?q=" + urllib.parse.quote_plus(query)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 MYRA-OpenSource/5.1"})
    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        text = re.sub(r"<script[\s\S]*?</script>|<style[\s\S]*?</style>", " ", raw, flags=re.I)
        text = html.unescape(re.sub(r"<[^>]+>", " ", text))
        return re.sub(r"\s+", " ", text).strip()[:3500]
    except Exception:
        return ""


class HistoryItem(BaseModel):
    role: str
    content: str


class ChatReq(BaseModel):
    prompt: str
    history: List[HistoryItem] = []


class CodeReq(BaseModel):
    prompt: str
    max_retries: int = 3


class SearchReq(BaseModel):
    query: str


class FixReq(BaseModel):
    filename: str
    code: str
    instruction: str


@app.get("/")
def health():
    return {"status": "online", "name": "MYRA Open-Source AI", "version": "5.1", "models": get_live_free_models()}


@app.post("/chat-stream")
def chat_stream(req: ChatReq, x_api_key: Optional[str] = Header(default=None)):
    verify_key(x_api_key)
    msgs = [{"role": "system", "content": SYSTEM_CHAT_PROMPT}]
    for h in req.history[-10:]:
        role = "user" if h.role == "user" else "assistant"
        msgs.append({"role": role, "content": h.content[:1500]})
    msgs.append({"role": "user", "content": req.prompt[:8000]})
    return StreamingResponse(stream_llm(msgs), media_type="text/plain; charset=utf-8")


@app.post("/code-agent")
def code_agent(req: CodeReq, x_api_key: Optional[str] = Header(default=None)):
    verify_key(x_api_key)
    task = req.prompt.strip()
    if not task:
        raise HTTPException(status_code=400, detail="कोड के लिए टास्क लिखें।")

    if not wants_python(task):
        raw = ask_llm(
            [
                {"role": "system", "content": SYSTEM_APP_PROMPT},
                {"role": "user", "content": f"Build a complete, compact, ready-to-use mobile web app for: {task}"},
            ],
            temperature=0.3,
            max_tokens=4000,
        )
        code = extract_code(raw, prefer_html=True)
        return {"lang": "html", "status": "success", "final_code": code, "output": "", "history": [1]}

    retries = max(1, min(req.max_retries, 3))
    history = []
    code = ""
    last_err = ""
    msgs = [
        {"role": "system", "content": "Return ONLY clean executable Python 3 code inside ```python ... ``` block. No input() calls."},
        {"role": "user", "content": task},
    ]
    for attempt in range(1, retries + 1):
        raw = ask_llm(msgs, temperature=0.2, max_tokens=2500)
        code = extract_code(raw)
        ok, out, err = run_python_safe(code)
        history.append({"attempt": attempt, "ok": ok})
        if ok:
            return {"lang": "python", "status": "success", "final_code": code, "output": out, "history": history}
        last_err = err
        msgs.append({"role": "assistant", "content": f"```python\n{code}\n```"})
        msgs.append({"role": "user", "content": f"Fix this Python error and return complete fixed code:\n{err}"})

    return {"lang": "python", "status": "error", "final_code": code, "error": last_err, "history": history}


@app.post("/search")
def search_web(req: SearchReq, x_api_key: Optional[str] = Header(default=None)):
    verify_key(x_api_key)
    q = req.query.strip()
    if not q:
        raise HTTPException(status_code=400, detail="खोजने का विषय लिखें।")
    snippets = fetch_web_snippets(q)
    prompt = (
        f"सवाल: {q}\n\nवेब से मिली जानकारी:\n{snippets}\n\n"
        "ऊपर की जानकारी के आधार पर साफ, संक्षिप्त हिंदी में जवाब दो।"
        if snippets
        else f"सवाल: {q}\n\nसाफ, संक्षिप्त हिंदी में सही जानकारी दो।"
    )
    reply = ask_llm(
        [{"role": "system", "content": "तुम MYRA हो। वेब रिसर्च का सटीक और संक्षिप्त हिंदी सार देती हो।"}, {"role": "user", "content": prompt}],
        temperature=0.3,
        max_tokens=1500,
    )
    return {"reply": reply}


@app.post("/fix-code")
def fix_code(req: FixReq, x_api_key: Optional[str] = Header(default=None)):
    verify_key(x_api_key)
    raw = ask_llm(
        [
            {"role": "system", "content": "Return ONLY the complete updated file inside a single code block. Do not omit existing working code."},
            {"role": "user", "content": f"Filename: {req.filename}\nInstruction: {req.instruction}\n\nCurrent code:\n```\n{req.code[:29500]}\n```"},
        ],
        temperature=0.2,
        max_tokens=4500,
    )
    return {"fixed_code": extract_code(raw)}
