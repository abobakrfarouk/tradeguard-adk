"""TradeGuard — the ADK agent version, served as a small web app.

Four sequential Google ADK agents (intake -> check -> verify -> report). The model reads
the documents and explains; a deterministic rule engine decides the verdict. Nothing here
approves a shipment: every run ends in a record for a human reviewer.

Environment:
  GEMINI_API_KEY   required, a Google AI Studio key
  TG_MODEL         optional, model for the document reader (default gemini-flash-lite-latest)
  TG_AGENT_MODEL   optional, model for the four agent steps (default gemini-flash-lite-latest)
"""
import json
import os
import sys
import threading
import time
import traceback
import uuid

from flask import Flask, jsonify, render_template, request

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)

os.environ.setdefault("GOOGLE_GENAI_USE_VERTEXAI", "false")
os.environ.setdefault("GOOGLE_API_KEY", os.environ.get("GEMINI_API_KEY", ""))

from google.adk.runners import InMemoryRunner  # noqa: E402
from google.genai import types  # noqa: E402

from tradeguard import agent as A  # noqa: E402
from tradeguard import tools as T  # noqa: E402

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 40 * 1024 * 1024

UPLOAD_DIR = os.path.join(BASE, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

RUNS = {}
LOCK = threading.Lock()

STEPS = [
    ("intake_agent", "قراءة المستندات", "Intake: opens the case and reads every document"),
    ("check_agent", "تشغيل العشرين قاعدة", "Check: runs the rule engine"),
    ("verify_agent", "التحقق من الأدلة", "Verify: every finding must trace to a page and a quote"),
    ("report_agent", "كتابة السجل", "Report: writes the reviewer record"),
]

ALLOWED = (".pdf", ".png", ".jpg", ".jpeg")


def build_message(case_id, meta, files):
    return "CASE_ID: %s\nMETA: %s\n%s" % (
        case_id, json.dumps(meta, ensure_ascii=False),
        "\n".join("FILE: " + f for f in files))


async def run_agent(case_id, meta, files, state):
    runner = InMemoryRunner(agent=A.root_agent, app_name="tradeguard")
    session = await runner.session_service.create_session(app_name="tradeguard", user_id="reviewer")
    msg = types.Content(role="user", parts=[types.Part(text=build_message(case_id, meta, files))])
    started = time.time()
    async for ev in runner.run_async(user_id="reviewer", session_id=session.id, new_message=msg):
        author = getattr(ev, "author", "") or ""
        for fc in (ev.get_function_calls() or []):
            state["steps"].append({"kind": "tool", "agent": author, "name": fc.name,
                                   "args": {k: str(v)[:120] for k, v in (fc.args or {}).items()},
                                   "at": round(time.time() - started, 1)})
        if ev.content and ev.content.parts:
            for p in ev.content.parts:
                if getattr(p, "text", None) and p.text.strip():
                    state["steps"].append({"kind": "say", "agent": author,
                                           "text": p.text.strip()[:1200],
                                           "at": round(time.time() - started, 1)})
    state["seconds"] = round(time.time() - started, 1)
    return T.get_record(case_id)


def worker(run_id, case_id, meta, files):
    state = RUNS[run_id]
    try:
        import asyncio
        record = asyncio.run(run_agent(case_id, meta, files, state))
        state["record"] = record
        state["status"] = "done" if record else "error"
        if not record:
            state["error"] = "the run finished without a record"
    except Exception as e:
        state["status"] = "error"
        msg = str(e)
        if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
            state["error"] = ("The free model quota is used up right now (429). "
                              "Wait a minute and run the same documents again.")
        elif "503" in msg or "UNAVAILABLE" in msg:
            state["error"] = ("The model is busy right now (503). Run the same documents again in a moment.")
        else:
            state["error"] = msg[:400]
        state["trace"] = traceback.format_exc()[-1200:]
    finally:
        state["finished_at"] = time.time()


@app.get("/")
def index():
    return render_template("index.html", steps=STEPS,
                           model=os.environ.get("TG_MODEL", "gemini-flash-lite-latest"))


@app.get("/healthz")
def healthz():
    return jsonify({"ok": True, "key": bool(os.environ.get("GEMINI_API_KEY")),
                    "model": os.environ.get("TG_MODEL", "gemini-flash-lite-latest")})


@app.post("/check")
def check():
    if not os.environ.get("GEMINI_API_KEY"):
        return jsonify({"error": "GEMINI_API_KEY is not set on this server."}), 400
    uploads = [f for f in request.files.getlist("documents") if f and f.filename]
    if not uploads:
        return jsonify({"error": "No documents were uploaded."}), 400
    run_id = uuid.uuid4().hex[:12]
    case_dir = os.path.join(UPLOAD_DIR, run_id)
    os.makedirs(case_dir, exist_ok=True)
    files = []
    for f in uploads[:6]:
        name = os.path.basename(f.filename).replace("..", "_")
        if not name.lower().endswith(ALLOWED):
            continue
        path = os.path.join(case_dir, name)
        f.save(path)
        files.append(path)
    if not files:
        return jsonify({"error": "Only PDF, PNG or JPG documents are accepted."}), 400

    meta = {
        "role": request.form.get("role", "SME"),
        "direction": request.form.get("direction", "Import"),
        "origin": request.form.get("origin", ""),
        "destination": request.form.get("destination", "UAE (Dubai)"),
        "mode": request.form.get("mode", "Sea"),
        "product": request.form.get("product", ""),
        "hs_code": request.form.get("hs_code", ""),
    }
    case_id = "TG-" + time.strftime("%Y%m%d-%H%M%S") + "-" + run_id[:4].upper()
    RUNS[run_id] = {"status": "running", "steps": [], "case_id": case_id, "started": time.time(),
                    "documents": [os.path.basename(p) for p in files], "meta": meta,
                    "record": None, "error": None}
    threading.Thread(target=worker, args=(run_id, case_id, meta, files), daemon=True).start()
    return jsonify({"run_id": run_id, "case_id": case_id})


@app.get("/run/<run_id>")
def run_status(run_id):
    state = RUNS.get(run_id)
    if not state:
        return jsonify({"error": "unknown run"}), 404
    out = {k: state.get(k) for k in ("status", "steps", "case_id", "documents", "meta",
                                     "record", "error", "seconds")}
    return jsonify(out)


@app.get("/demo")
def demo_info():
    return jsonify({"case": "the four sample documents in /sample",
                    "note": "POST them to /check as multipart form field 'documents'."})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8080)), threaded=True)
