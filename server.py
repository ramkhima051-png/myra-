from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import List, Dict
import requests, subprocess, re, tempfile, os, json, shutil
from ddgs import DDGS
from bs4 import BeautifulSoup

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "").strip()
MODEL = os.environ.get("MYRA_MODEL", "meta-llama/llama-3.3-70b-instruct:free")
SECRET_KEY = os.environ.get("MYRA_SECRET", "myra1234")

class ChatReq(BaseModel):
    prompt: str
    history: List[Dict[str, str]] = []

class SearchReq(BaseModel):
    query: str

class Task(BaseModel):
    prompt: str
    max_retries: int = 3

class FixReq(BaseModel):
    filename: str
    code: str
    instruction: str

@app.get("/")
def home():
    return {"status": "MYRA AI v4.0 24x7 OpenRouter Server Online"}

def verify_key(x_api_key: str):
    if SECRET_KEY and x_api_key != SECRET_KEY:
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
        "X-Title": "MYRA AI v4.0"
    }

def ask_llm(prompt: str) -> str:
    res = requests.post(
        OPENROUTER_URL,
        headers=ai_headers(),
        json={"model": MODEL, "messages": [{"role": "user", "content": prompt}], "temperature": 0.4},
        timeout=90
    )
    if not res.ok:
        raise HTTPException(status_code=502, detail=f"OpenRouter Error: {res.text[:200]}")
    return res.json()["choices"][0]["message"]["content"]

def extract_code(text: str) -> str:
    match = re.search(r"```[a-zA-Z0-9_-]*\s*(.*?)```", text, re.DOTALL)
    return match.group(1).strip() if match else text.strip()

def run_python_isolated(code: str):
    tmpdir = tempfile.mkdtemp(prefix="myra_run_")
    script_path = os.path.join(tmpdir, "main.py")
    with open(script_path, "w", encoding="utf-8") as f:
        f.write(code)
    try:
        proc = subprocess.run(["python3", script_path], cwd=tmpdir, capture_output=True, text=True, timeout=25)
        return proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired:
        return 1, "", "Error: Code execution timed out (25s limit)."
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

def fetch_page_text(url: str, max_chars: int = 1200) -> str:
    try:
        r = requests.get(url, timeout=6, headers={"User-Agent": "Mozilla/5.0"})
        soup = BeautifulSoup(r.text, "html.parser")
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        return " ".join(soup.get_text(" ").split())[:max_chars]
    except Exception:
        return ""

@app.post("/chat-stream")
def chat_stream(req: ChatReq, x_api_key: str = Header(default="")):
    verify_key(x_api_key)
    msgs = [{"role": "system", "content": "तुम MYRA AI हो — एक तेज़, स्मार्ट और मददगार हिंदी पर्सनल असिस्टेंट। छोटा और साफ़ जवाब दो।"}]
    msgs.extend(req.history[-10:])
    msgs.append({"role": "user", "content": req.prompt})

    def generator():
        with requests.post(
            OPENROUTER_URL,
            headers=ai_headers(),
            json={"model": MODEL, "messages": msgs, "stream": True, "temperature": 0.6},
            stream=True,
            timeout=120
        ) as r:
            for line in r.iter_lines():
                if not line:
                    continue
                s = line.decode("utf-8")
                if not s.startswith("data: "):
                    continue
                data_str = s[6:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    token = json.loads(data_str)["choices"][0]["delta"].get("content", "")
                    if token:
                        yield token
                except Exception:
                    continue

    return StreamingResponse(generator(), media_type="text/plain; charset=utf-8")

@app.post("/search")
def search_endpoint(req: SearchReq, x_api_key: str = Header(default="")):
    verify_key(x_api_key)
    blocks = []
    with DDGS() as ddgs:
        results = list(ddgs.text(req.query, max_results=4))
    for i, r in enumerate(results):
        url = r.get("href", "")
        deep = fetch_page_text(url) if i < 2 and url else ""
        blocks.append(f"स्रोत {i+1}: {r.get('title', '')} ({url})\nस्निपेट: {r.get('body', '')}\nपेज टेक्स्ट: {deep}")
    if not blocks:
        return {"reply": "इंटरनेट पर कोई साफ़ जानकारी नहीं मिली।"}
    prompt = "नीचे दिए वेब नतीजों के आधार पर छोटा, सटीक हिंदी जवाब दो और मुख्य लिंक बताओ:\n\nसवाल: " + req.query + "\n\n" + "\n\n".join(blocks)
    return {"reply": ask_llm(prompt).strip()}

@app.post("/code-agent")
def code_agent(task: Task, x_api_key: str = Header(default="")):
    verify_key(x_api_key)
    low = task.prompt.lower()
    if any(k in low for k in ["html", "css", "website", "वेबसाइट", "कैलकुलेटर", "webpage", "game", "गेम"]):
        prompt = "Write a complete, single-file, mobile-friendly HTML/CSS/JS solution. Output ONLY inside ```html ```.\nTask: " + task.prompt
        return {"status": "success", "lang": "html", "final_code": extract_code(ask_llm(prompt))}
    logs = []
    current_prompt = "Write complete, runnable Python 3 code using standard library only. Output ONLY inside ```python ```.\nTask: " + task.prompt
    for attempt in range(1, task.max_retries + 1):
        code = extract_code(ask_llm(current_prompt))
        rc, out, err = run_python_isolated(code)
        logs.append({"attempt": attempt, "returncode": rc, "code": code, "stdout": out, "stderr": err})
        if rc == 0:
            return {"status": "success", "lang": "python", "final_code": code, "output": out, "history": logs}
        current_prompt = f"Fix this Python code completely.\nTask: {task.prompt}\nCode:\n```python\n{code}\n```\nError:\n{err}\nOutput ONLY fixed code inside ```python ```."
    return {"status": "failed", "lang": "python", "final_code": code, "error": err, "history": logs}

@app.post("/fix-code")
def fix_code(req: FixReq, x_api_key: str = Header(default="")):
    verify_key(x_api_key)
    prompt = f"Modify or fix `{req.filename}` per instruction.\nInstruction: {req.instruction}\nCurrent:\n```\n{req.code}\n```\nOutput ONLY complete updated code inside ``` ```."
    return {"fixed_code": extract_code(ask_llm(prompt))}
