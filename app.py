import json, re, os, requests
from flask import Flask, render_template, request
from markupsafe import escape
from dotenv import load_dotenv

load_dotenv()
app = Flask(__name__)

# --- Ollama config ---
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gemma:2b")

def ask_ollama(prompt: str) -> str:
    """Call local Ollama /api/generate (no streaming)."""
    r = requests.post(
        f"{OLLAMA_HOST}/api/generate",
        json={
            "model": OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {"num_ctx": 512}
        },
        timeout=120
    )
    r.raise_for_status()
    data = r.json()
    return (data.get("response") or "").strip()

# In-memory store of uploaded commits
COMMITS = []

def normalize(s):  # cheap casefold
    return (s or "").lower()

def retrieve_commits(query, k=8):
    """Very simple keyword retriever over message/author; ranks by hits + recency."""
    q = normalize(query)
    terms = [t for t in re.split(r"\W+", q) if t]
    scored = []
    for i, c in enumerate(COMMITS):
        text = f"{c.get('message','')} {c.get('author','')}".lower()
        score = sum(text.count(t) for t in terms)
        if score > 0:
            # favor recent lines (later lines in NDJSON are usually newer if you exported newest-first; if not, ignore recency)
            scored.append((score + i*1e-6, c))
    # sort by score desc
    scored.sort(key=lambda x: x[0], reverse=True)
    return [c for _, c in scored[:k]]

def build_prompt(question, hits):
    bullets = []
    for h in hits:
        bullets.append(f"- {h.get('date')} | {h.get('author')} | {h.get('message')} | {h.get('sha')}")
    facts = "\n".join(bullets) if bullets else "No matching commits found."
    return f"""You answer non-technically about a repository's history using ONLY the facts below.
If unsure, say you don't know. Summarize who/when/what.

Facts:
{facts}

Question: {question}
Answer:"""

@app.get("/")
def home():
    return render_template("index.html")

@app.post("/upload")
def upload():
    # parse file from request.files["commits"], index, etc.
    #return "<div class='text-green-700'>✓ File Uploaded.</div>"
    f = request.files.get("commits")
    if not f:
        return "<div class='text-red-700'>No file uploaded.</div>", 400

    # Read NDJSON line by line
    count = 0
    COMMITS.clear()
    for line in f.stream:
        line = line.decode("utf-8").strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            COMMITS.append(obj)
            count += 1
        except json.JSONDecodeError:
            # skip bad lines, but you could collect errors if you want
            continue

    return f"<div class='text-green-700'>✓ Indexed {count} commits.</div>"

@app.post("/ask")
def ask():
    # run retrieval + LLM, then return an HTML partial
    q = request.form.get("q", "").strip()
    if not q:
        return "<div class='text-red-700'>Please enter a question.</div>", 400
    if not COMMITS:
        return "<div class='text-amber-700'>No commits indexed yet. Upload a file first.</div>", 400

    hits = retrieve_commits(q, k=8)
    prompt = build_prompt(q, hits)

    try:
        answer = ask_ollama(prompt)
    except Exception as e:
        answer = f"LLM error: {e}"

    # Render sources list (use html_url if present; fallback to SHA)
    items_html = "".join(
        f"<li><a class='underline' target='_blank' href='{h.get('html_url') or '#'}'>"
        f"{escape(h.get('message') or '(no message)')}</a> "
        f"<span class='text-gray-500'>({escape(h.get('author') or 'unknown')} • "
        f"{escape(h.get('date') or 'unknown')} • {escape(h.get('sha','')[:7])})</span></li>"
        for h in hits
    ) or "<li class='text-gray-400'>No matching commits found.</li>"

    return f"""
      <div class='rounded-xl border p-4'>
        <div class='prose max-w-none'><p>{escape(answer)}</p></div>
      </div>
      <div class='rounded-xl border p-4'>
        <h4 class='font-medium mb-2'>Sources</h4>
        <ul class='list-disc ml-5 text-sm'>{items_html}</ul>
      </div>
    """

if __name__ == "__main__":
    app.run(debug=True)