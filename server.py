from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from typing import List, Dict
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
from urllib.parse import urlparse
import requests, subprocess, re, tempfile, os, json, shutil, secrets, threading, time, ast, socket, ipaddress
from ddgs import DDGS
from bs4 import BeautifulSoup

app = FastAPI()

ALLOWED_ORIGINS = [
    "https://ramkhima051-png.github.io",
    "http://localhost:5500",
    "http://127.0.0.1:5500",
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-API-Key"],
)

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "").strip()
# कमी #1 फिक्स: कोई हार्डकोडेड डिफ़ॉल्ट पासवर्ड नहीं (सच्चा Fail-Closed)
SECRET_KEY = os.environ.get("MYRA_SECRET", "").strip()

_raw_models = [
    os.environ.get("MYRA_MODEL", "openrouter/free").strip(),
    "openrouter/free",
    "meta-llama/llama-3.3-70b-instruct:free",
    "google/gemma-3-27b-it:free",
]
FALLBACK_MODELS = list(dict.fromkeys([m for m in _raw_models if m]))

_thread_local = threading.local()
def get_session() -> requests.Session:
    if not hasattr(_thread_local, "session"):
        _thread_local.session = requests.Session()
    return _thread_local.session

# कमी #5 फिक्स: X-Forwarded-For का आखिरी (प्रॉक्सी द्वारा जोड़ा गया) IP इस्तेमाल करना
_rate_lock = threading.Lock()
_rate_hits: Dict[str, List[float]] = defaultdict(list)

def get_client_ip(request: Request) -> str:
    xff = request.headers.get("x-forwarded-for", "")
    if xff:
        parts = [p.strip() for p in xff.split(",") if p.strip()]
        if parts:
            return parts[-1]
    return request.client.host if request.client else "unknown"

def check_rate_limit(request: Request, limit: int = 25, window: int = 60):
    ip = get_client_ip(request)
    now = time.monotonic()
    with _rate_lock:
        hits = [t for t in _rate_hits[ip] if now - t < window]
        if len(hits) >= limit:
            _rate_hits[ip] = hits
            raise HTTPException(status_code=429, detail="बहुत ज़्यादा रिक्वेस्ट। 1 मिनट बाद कोशिश करें।")
        hits.append(now)
        _rate_hits[ip] = hits
        if len(_rate_hits) > 500:
            stale = [k for k, v in _rate_hits.items() if not v or now - v[-1] > window]
            for k in stale:
                del _rate_hits[k]

class ChatReq(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=8000)
    history: List[Dict[str, str]] = Field(default_factory=list, max_length=20)

class SearchReq(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)

class Task(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=4000)
    max_retries: int = Field(default=3, ge=1, le=3)

class FixReq(BaseModel):
    filename: str = Field(..., min_length=1, max_length=120)
    code: str = Field(..., max_length=30000)
    instruction: str = Field(..., min_length=1, max_length=2000)

@app.get("/")
def home():
    return {"status": "MYRA AI v4.3 Hardened Server Online"}

def verify_key(x_api_key: str):
    if not SECRET_KEY:
        raise HTTPException(status_code=500, detail="Render Environment में MYRA_SECRET सेट नहीं है।")
    if not secrets.compare_digest(x_api_key or "", SECRET_KEY):
        raise HTTPException(status_code=401, detail="Invalid Secret Password")

def ai_headers():
    key = OPENROUTER_API_KEY
    if key.startswith("Sk-"):
        key = "s" + key[1:]
    if not key:
        raise HTTPException(status_code=500, detail="Render में OPENROUTER_API_KEY सेट नहीं है।")
    return {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://ramkhima051-png.github.io/myra-/",
        "X-Title": "MYRA AI v4.3",
    }

# कमी #6 फिक्स: ग्लोबल डेडलाइन बजट ताकि Render 502 से पहले साफ़ जवाब मिले
def ask_llm(prompt: str, max_tokens: int = 2000, deadline: float = 0.0) -> str:
    headers = ai_headers()
    sess = get_session()
    last_err = ""
    for model in FALLBACK_MODELS:
        remaining = (deadline - time.monotonic()) if deadline else 25.0
        if remaining < 5.0:
            last_err = "Request time budget exceeded"
            break
        read_timeout = min(25.0, remaining)
        try:
            res = sess.post(
                OPENROUTER_URL,
                headers=headers,
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.4,
                    "max_tokens": max_tokens,
                },
                timeout=(5, read_timeout),
            )
            if res.ok:
                data = res.json()
                if "error" in data:
                    last_err = f"{model}: {data['error']}"
                    continue
                msg = data.get("choices", [{}])[0].get("message", {})
                content = msg.get("content") or ""
                if content.strip():
                    return content
                last_err = f"{model}: Empty response"
            else:
                last_err = f"{model} ({res.status_code}): {res.text[:160]}"
        except Exception as e:
            last_err = f"{model}: {str(e)[:120]}"
    raise HTTPException(status_code=502, detail=f"OpenRouter Error: {last_err}")

def extract_code(text: str, preferred_lang: str = "") -> str:
    blocks = re.findall(r"```([a-zA-Z0-9_-]*)\s*(.*?)```", text, re.DOTALL)
    if not blocks:
        return text.strip()
    if preferred_lang:
        matched = [b.strip() for lang, b in blocks if lang.lower() == preferred_lang.lower() and b.strip()]
        if matched:
            return max(matched, key=len)
    return max((b.strip() for _, b in blocks), key=len)

# कमी #3 फिक्स: ब्लैकलिस्ट की जगह सख्त व्हाइटलिस्ट + खतरनाक बिल्ट-इन ब्लॉक
ALLOWED_STDLIB = {
    "math", "random", "datetime", "json", "re", "itertools", "collections",
    "statistics", "decimal", "fractions", "string", "functools", "operator",
    "heapq", "bisect", "typing", "dataclasses", "enum", "time", "calendar", "textwrap"
}
BANNED_CALLS = {
    "open", "exec", "eval", "compile", "__import__", "getattr", "setattr",
    "delattr", "globals", "locals", "vars", "breakpoint", "input"
}

def check_code_safety(code: str) -> str:
    if "__" in code and any(d in code for d in ("__subclasses__", "__builtins__", "__globals__", "__import__", "__loader__")):
        return "Security Error: प्रतिबंधित dunder एक्सेस की अनुमति नहीं है।"
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return ""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in ALLOWED_STDLIB:
                    return f"Security Error: मॉड्यूल '{alias.name}' व्हाइटलिस्ट में नहीं है।"
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root not in ALLOWED_STDLIB:
                return f"Security Error: मॉड्यूल '{node.module}' व्हाइटलिस्ट में नहीं है।"
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in BANNED_CALLS:
                return f"Security Error: फंक्शन '{node.func.id}()' सैंडबॉक्स में बंद है।"
    return ""

# कमी #2 फिक्स: preexec_fn हटाकर चाइल्ड-साइड रैपर से सुरक्षित RLIMIT (डेडलॉक-फ्री)
_RUNNER_WRAPPER = """
import sys
try:
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (8, 8))
    resource.setrlimit(resource.RLIMIT_AS, (320 * 1024 * 1024, 320 * 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1024 * 1024, 1024 * 1024))
except Exception:
    pass
with open(sys.argv[1], "r", encoding="utf-8") as _f:
    _src = _f.read()
exec(compile(_src, "main.py", "exec"), {"__name__": "__main__"})
"""

def run_python_isolated(code: str):
    sec_err = check_code_safety(code)
    if sec_err:
        return 1, "", sec_err
    tmpdir = tempfile.mkdtemp(prefix="myra_run_")
    script_path = os.path.join(tmpdir, "main.py")
    runner_path = os.path.join(tmpdir, "_runner.py")
    with open(script_path, "w", encoding="utf-8") as f:
        f.write(code)
    with open(runner_path, "w", encoding="utf-8") as f:
        f.write(_RUNNER_WRAPPER)
    safe_env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONIOENCODING": "utf-8"}
    try:
        proc = subprocess.run(
            ["python3", "-I", runner_path, script_path],
            cwd=tmpdir,
            env=safe_env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=10,
        )
        return proc.returncode, proc.stdout[:4000], proc.stderr[:2000]
    except subprocess.TimeoutExpired:
        return 1, "", "Error: Code execution timed out (10s limit)."
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

# कमी #4 फिक्स: SSRF प्रोटेक्शन (सिर्फ पब्लिक ग्लोबल IP + allow_redirects=False)
def is_public_url(url: str) -> bool:
    try:
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            return False
        infos = socket.getaddrinfo(parsed.hostname, None)
        for info in infos:
            ip = ipaddress.ip_address(info[4][0])
            if not ip.is_global:
                return False
        return bool(infos)
    except Exception:
        return False

def fetch_page_text(url: str, max_chars: int = 1000, max_bytes: int = 150_000) -> str:
    if not is_public_url(url):
        return ""
    try:
        sess = get_session()
        with sess.get(
            url,
            timeout=(3, 4),
            stream=True,
            allow_redirects=False,
            headers={"User-Agent": "Mozilla/5.0"},
        ) as r:
            if not r.ok:
                return ""
            ctype = r.headers.get("Content-Type", "").lower()
            if "text/html" not in ctype and "text/plain" not in ctype:
                return ""
            chunks, total = [], 0
            for chunk in r.iter_content(chunk_size=8192):
                if not chunk:
                    continue
                chunks.append(chunk)
                total += len(chunk)
                if total >= max_bytes:
                    break
            raw_html = b"".join(chunks).decode(r.encoding or "utf-8", errors="ignore")
        soup = BeautifulSoup(raw_html, "html.parser")
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        return " ".join(soup.get_text(" ").split())[:max_chars]
    except Exception:
        return ""

# कमी #8 फिक्स: खाली मैसेज हटाना और लगातार एक ही रोल को मर्ज करना
def sanitize_history(history: List[Dict[str, str]]) -> List[Dict[str, str]]:
    cleaned: List[Dict[str, str]] = []
    for m in history[-10:]:
        role = m.get("role")
        content = str(m.get("content", "")).strip()[:2000]
        if role not in ("user", "assistant") or not content:
            continue
        if cleaned and cleaned[-1]["role"] == role:
            cleaned[-1]["content"] = (cleaned[-1]["content"] + "\n" + content)[:2000]
        else:
            cleaned.append({"role": role, "content": content})
    if cleaned and cleaned[-1]["role"] == "user":
        cleaned.pop()
    return cleaned

@app.post("/chat-stream")
def chat_stream(req: ChatReq, request: Request, x_api_key: str = Header(default="")):
    verify_key(x_api_key)
    check_rate_limit(request)
    headers = ai_headers()
    msgs = [{"role": "system", "content": "तुम MYRA AI हो — एक तेज़, स्मार्ट और मददगार हिंदी पर्सनल असिस्टेंट। छोटा और साफ़ जवाब दो।"}]
    msgs.extend(sanitize_history(req.history))
    msgs.append({"role": "user", "content": req.prompt.strip()})

    def generator():
        sess = get_session()
        last_err = ""
        for model in FALLBACK_MODELS:
            sent_any = False
            try:
                with sess.post(
                    OPENROUTER_URL,
                    headers=headers,
                    json={
                        "model": model,
                        "messages": msgs,
                        "stream": True,
                        "temperature": 0.6,
                        "max_tokens": 2048,  # कमी #9 फिक्स: reasoning मॉडल्स के लिए पर्याप्त टोकन
                    },
                    stream=True,
                    timeout=(6, 45),
                ) as r:
                    if not r.ok:
                        last_err = f"{model} ({r.status_code}): {r.text[:180]}"
                        continue
                    mid_err = ""
                    for line in r.iter_lines():
                        if not line:
                            continue
                        s = line.decode("utf-8", errors="ignore")
                        if not s.startswith("data: "):
                            continue
                        data_str = s[6:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data_str)
                            if "error" in chunk:
                                mid_err = f"{model}: {chunk['error']}"
                                break
                            delta = chunk.get("choices", [{}])[0].get("delta", {})
                            token = delta.get("content") or ""
                            if token:
                                sent_any = True
                                yield token
                        except Exception:
                            continue
                    # कमी #7 फिक्स: आधी चैट कटने पर स्पष्ट चेतावनी
                    if sent_any:
                        if mid_err:
                            yield f"\n\n⚠️ [जवाब बीच में रुक गया: {mid_err[:120]}]"
                        return
                    last_err = mid_err or f"{model}: Empty stream"
            except Exception as e:
                if sent_any:
                    yield "\n\n⚠️ [कनेक्शन बीच में टूट गया]"
                    return
                last_err = f"{model}: {str(e)[:120]}"
        yield f"⚠️ AI जवाब नहीं दे सका। एरर: {last_err}"

    return StreamingResponse(generator(), media_type="text/plain; charset=utf-8")

@app.post("/search")
def search_endpoint(req: SearchReq, request: Request, x_api_key: str = Header(default="")):
    verify_key(x_api_key)
    check_rate_limit(request)
    deadline = time.monotonic() + 70.0
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(req.query, max_results=4))
    except Exception as e:
        return {"reply": f"वेब सर्च अभी व्यस्त है (Rate Limit)। कृपया थोड़ी देर बाद कोशिश करें। ({str(e)[:80]})"}

    if not results:
        return {"reply": "इंटरनेट पर कोई साफ़ जानकारी नहीं मिली।"}

    urls = [r.get("href", "") for r in results[:2]]
    with ThreadPoolExecutor(max_workers=2) as pool:
        pages = list(pool.map(fetch_page_text, urls))

    blocks = []
    for i, r in enumerate(results):
        url = r.get("href", "")
        deep = pages[i] if i < len(pages) else ""
        blocks.append(f"स्रोत {i+1}: {r.get('title', '')} ({url})\nस्निपेट: {r.get('body', '')}\nपेज टेक्स्ट: {deep}")

    prompt = "नीचे दिए वेब नतीजों के आधार पर छोटा, सटीक हिंदी जवाब दो और मुख्य लिंक बताओ:\n\nसवाल: " + req.query + "\n\n" + "\n\n".join(blocks)
    return {"reply": ask_llm(prompt, deadline=deadline).strip()}

@app.post("/code-agent")
def code_agent(task: Task, request: Request, x_api_key: str = Header(default="")):
    verify_key(x_api_key)
    check_rate_limit(request)
    deadline = time.monotonic() + 75.0
    low = task.prompt.lower()
    # कमी #10 फिक्स: स्पष्ट वेब/HTML आउटपुट को प्राथमिकता
    explicit_web = any(k in low for k in ["html", "css", "website", "वेबसाइट", "webpage", "landing page"])
    wants_python = any(k in low for k in ["python", "पायथन", "script", "स्क्रिप्ट"])
    generic_ui = any(k in low for k in ["कैलकुलेटर", "calculator", "game", "गेम"])

    if explicit_web or (generic_ui and not wants_python):
        prompt = "Write a complete, single-file, mobile-friendly HTML/CSS/JS solution. Output ONLY inside ```html ```.\nTask: " + task.prompt
        return {"status": "success", "lang": "html", "final_code": extract_code(ask_llm(prompt, max_tokens=2600, deadline=deadline), "html")}

    logs = []
    current_prompt = (
        "Write complete, non-interactive runnable Python 3 code using ONLY pure math/data standard library "
        "(no file I/O, no os/sys, no input(), no network). Output ONLY inside ```python ```.\nTask: " + task.prompt
    )
    code, err = "", ""
    for attempt in range(1, task.max_retries + 1):
        if time.monotonic() > deadline - 12.0:
            err = "Time budget reached before next retry."
            break
        code = extract_code(ask_llm(current_prompt, max_tokens=1800, deadline=deadline), "python")
        rc, out, err = run_python_isolated(code)
        logs.append({"attempt": attempt, "returncode": rc, "code": code, "stdout": out, "stderr": err})
        if rc == 0:
            return {"status": "success", "lang": "python", "final_code": code, "output": out, "history": logs}
        current_prompt = f"Fix this Python code completely (pure standard library only, no os/open/input).\nTask: {task.prompt}\nCode:\n```python\n{code}\n```\nError:\n{err}\nOutput ONLY fixed code inside ```python ```."
    return {"status": "failed", "lang": "python", "final_code": code, "error": err, "history": logs}

@app.post("/fix-code")
def fix_code(req: FixReq, request: Request, x_api_key: str = Header(default="")):
    verify_key(x_api_key)
    check_rate_limit(request)
    deadline = time.monotonic() + 75.0
    prompt = f"Modify or fix `{req.filename}` per instruction.\nInstruction: {req.instruction}\nCurrent:\n```\n{req.code}\n```\nOutput ONLY complete updated code inside ``` ```."
    return {"fixed_code": extract_code(ask_llm(prompt, max_tokens=2600, deadline=deadline))}
