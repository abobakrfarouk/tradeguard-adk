"""TradeGuard — the ADK agent version, served with Streamlit.

Same logic as the Flask app: four sequential Google ADK agents (intake -> check ->
verify -> report). The model reads the documents and explains; a deterministic
20-rule engine decides the verdict. Nothing here approves a shipment.

Environment:
  GEMINI_API_KEY   required, a Google AI Studio key (set it in the app's Secrets)
  TG_MODEL         optional, model for the document reader
"""
import asyncio
import json
import os
import time
import traceback

import streamlit as st

st.set_page_config(page_title="TradeGuard — نسخة الوكيل", page_icon="📦", layout="centered")


def _secret(name):
    try:
        v = st.secrets.get(name)
        if v:
            return str(v)
    except Exception:
        pass
    return os.environ.get(name, "")


os.environ.setdefault("GEMINI_API_KEY", _secret("GEMINI_API_KEY"))
os.environ.setdefault("GOOGLE_API_KEY", os.environ.get("GEMINI_API_KEY", ""))
os.environ.setdefault("GOOGLE_GENAI_USE_VERTEXAI", "false")
os.environ.setdefault("TG_MODEL", _secret("TG_MODEL") or "gemini-flash-lite-latest")

from google.adk.runners import InMemoryRunner  # noqa: E402
from google.genai import types  # noqa: E402

from tradeguard import agent as A  # noqa: E402
from tradeguard import tools as T  # noqa: E402

STEPS = [
    ("intake", "قراءة المستندات", "يفتح الحالة ويقرأ كل مستند"),
    ("check", "تشغيل العشرين قاعدة", "محرك القواعد يحدد النتيجة"),
    ("verify", "التحقق من الأدلة", "كل ملاحظة لازم ليها صفحة واقتباس"),
    ("report", "كتابة السجل", "سجل للمراجع البشري"),
]

ALLOWED = (".pdf", ".png", ".jpg", ".jpeg")

st.markdown(
    """
    <style>
      .stApp, .stApp p, .stApp label, .stApp span { direction: rtl; text-align: right; }
      .stApp { font-family: "Segoe UI", Tahoma, Arial, sans-serif; }
      .tg-hero { background: #0f172a; color: #fff; border-radius: 14px; padding: 18px 20px; margin-bottom: 18px; }
      .tg-hero h1 { font-size: 1.5rem; margin: 0 0 6px 0; color: #fff; }
      .tg-hero p { margin: 0; color: #cbd5e1; font-size: .95rem; line-height: 1.7; }
      .tg-verdict { border-radius: 12px; padding: 14px 16px; font-weight: 700; font-size: 1.1rem; margin: 6px 0 14px 0; }
      .tg-review { background: #fff4e5; border: 1px solid #f0b46b; color: #8a4b00; }
      .tg-ready { background: #e8f7ee; border: 1px solid #7bc79a; color: #166534; }
      .tg-mono { direction: ltr; unicode-bidi: isolate; text-align: left; font-family: ui-monospace, Menlo, Consolas, monospace; }
      .tg-quote { border-right: 3px solid #94a3b8; padding: 6px 10px; margin: 6px 0; color: #334155; font-size: .9rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="tg-hero">
      <h1>TradeGuard — نسخة الوكيل</h1>
      <p>أربع خطوات وكيل متتابعة (Google ADK): قراءة المستندات، تشغيل العشرين قاعدة، التحقق من الأدلة، كتابة السجل.
      الموديل يقرأ ويشرح، ومحرك القواعد هو اللي بيحدد النتيجة. مفيش شحنة بتتعتمد هنا، كل تشغيل بينتهي بسجل لمراجع بشري.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if not os.environ.get("GEMINI_API_KEY"):
    st.error("مفتاح GEMINI_API_KEY مش متسجّل على الخدمة. لازم يتضاف في إعدادات التطبيق قبل التشغيل.")


async def _run_agent(case_id, meta, files, state):
    runner = InMemoryRunner(agent=A.root_agent, app_name="tradeguard")
    session = await runner.session_service.create_session(app_name="tradeguard", user_id="reviewer")
    text = "CASE_ID: %s\nMETA: %s\n%s" % (
        case_id,
        json.dumps(meta, ensure_ascii=False),
        "\n".join("FILE: " + f for f in files),
    )
    msg = types.Content(role="user", parts=[types.Part(text=text)])
    started = time.time()
    async for ev in runner.run_async(user_id="reviewer", session_id=session.id, new_message=msg):
        author = getattr(ev, "author", "") or ""
        for fc in (ev.get_function_calls() or []):
            state.append({"kind": "tool", "agent": author, "name": fc.name,
                          "at": round(time.time() - started, 1)})
        if ev.content and ev.content.parts:
            for p in ev.content.parts:
                if getattr(p, "text", None) and p.text.strip():
                    state.append({"kind": "say", "agent": author,
                                  "text": p.text.strip()[:600],
                                  "at": round(time.time() - started, 1)})
    return T.get_record(case_id), round(time.time() - started, 1)


def _save_uploads(uploads, workdir):
    files = []
    for u in uploads[:6]:
        name = os.path.basename(u.name).replace("..", "_")
        if not name.lower().endswith(ALLOWED):
            continue
        path = os.path.join(workdir, name)
        with open(path, "wb") as fh:
            fh.write(u.getbuffer())
        files.append(path)
    return files


with st.form("case"):
    st.markdown("**بيانات الشحنة**")
    c1, c2 = st.columns(2)
    role = c1.selectbox("الدور", ["SME", "Importer", "Exporter", "Freight forwarder"], index=0)
    direction = c2.selectbox("الاتجاه", ["Import", "Export"], index=0)
    c3, c4 = st.columns(2)
    origin = c3.text_input("بلد المنشأ", value="China")
    destination = c4.text_input("بلد الوصول", value="UAE (Dubai)")
    c5, c6 = st.columns(2)
    mode = c5.selectbox("وسيلة النقل", ["Sea", "Air", "Land"], index=0)
    hs_code = c6.text_input("كود HS", value="701399")
    product = st.text_input("المنتج", value="Decorative glass vase")
    uploads = st.file_uploader(
        "مستندات الشحنة (PDF أو صورة، من ١ لـ٦ مستندات)",
        type=["pdf", "png", "jpg", "jpeg"],
        accept_multiple_files=True,
    )
    go = st.form_submit_button("افحص الشحنة", use_container_width=True, type="primary")

if go:
    if not uploads:
        st.warning("ارفع المستندات الأول.")
    elif not os.environ.get("GEMINI_API_KEY"):
        st.warning("مفتاح GEMINI_API_KEY مش متسجّل على الخدمة.")
    else:
        workdir = os.path.join("/tmp", "tg-" + str(int(time.time())))
        os.makedirs(workdir, exist_ok=True)
        files = _save_uploads(uploads, workdir)
        if not files:
            st.warning("الملفات المسموح بها PDF أو PNG أو JPG بس.")
        else:
            meta = {"role": role, "direction": direction, "origin": origin,
                    "destination": destination, "mode": mode, "product": product,
                    "hs_code": hs_code}
            case_id = "TG-" + time.strftime("%Y%m%d-%H%M%S")
            steps = []
            record = None
            seconds = 0.0
            last_exc = None
            try:
                with st.spinner("الوكيل بيقرأ المستندات ويشغّل القواعد..."):
                    for attempt in range(4):
                        try:
                            record, seconds = asyncio.run(_run_agent(case_id, meta, files, steps))
                            break
                        except Exception as exc:
                            last_exc = exc
                            text = str(exc)
                            if ("503" in text or "UNAVAILABLE" in text or "429" in text
                                    or "RESOURCE_EXHAUSTED" in text) and attempt < 3:
                                time.sleep(6 * (attempt + 1))
                                continue
                            raise
                    if record is None and last_exc is not None:
                        raise last_exc
                st.session_state["result"] = {"record": record, "steps": steps,
                                              "seconds": seconds, "meta": meta,
                                              "documents": [os.path.basename(p) for p in files],
                                              "case_id": case_id}
            except Exception as exc:
                msg = str(exc)
                if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                    st.error("كوتة الموديل المجانية خلصت دلوقتي (429). استنى دقيقة وجرّب نفس المستندات تاني.")
                elif "503" in msg or "UNAVAILABLE" in msg:
                    st.error("الموديل مشغول دلوقتي (503). جرّب نفس المستندات تاني بعد لحظات.")
                else:
                    print(traceback.format_exc(), flush=True)
                    st.error("التشغيل وقف: " + msg[:300])
                    with st.expander("تفاصيل الخطأ"):
                        st.code(traceback.format_exc()[-2000:])

res = st.session_state.get("result")
if res and res.get("record"):
    rec = res["record"]
    verdict = str(rec.get("verdict", ""))
    summary = rec.get("summary") or {}
    cls = "tg-ready" if "READY" in verdict and "REVIEW" not in verdict else "tg-review"
    st.markdown(
        '<div class="tg-verdict %s">%s</div>' % (cls, verdict or "بدون نتيجة"),
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("ناجح", summary.get("pass", 0))
    m2.metric("فاشل", summary.get("fail", 0))
    m3.metric("محتاج مراجعة", summary.get("review", 0))
    m4.metric("الزمن", "%.1f ث" % res.get("seconds", 0))

    st.caption("الحالة: %s — المستندات: %s" % (
        res.get("case_id", ""), "، ".join(res.get("documents", []))))

    findings = rec.get("findings") or []
    bad = [f for f in findings if str(f.get("result")) != "PASS"]
    if bad:
        st.markdown("**الملاحظات اللي مش ناجحة**")
        for f in bad:
            with st.container(border=True):
                st.markdown("**%s** — %s (%s)" % (f.get("check", ""), f.get("result", ""), f.get("rule_id", "")))
                if f.get("detail"):
                    st.write(f["detail"])
                for ev in (f.get("evidence") or []):
                    page = ev.get("page")
                    page_txt = ("صفحة %s" % page) if page else "بدون صفحة"
                    st.markdown(
                        '<div class="tg-quote">%s — %s<br/>«%s»</div>' % (
                            ev.get("doc", ""), page_txt, (ev.get("quote") or "")[:300]),
                        unsafe_allow_html=True)

    with st.expander("كل الفحوص (%d)" % len(findings)):
        for f in findings:
            st.markdown(
                '<span class="tg-mono">%s</span> — %s — %s' % (
                    f.get("rule_id", ""), f.get("result", ""), f.get("check", "")),
                unsafe_allow_html=True)

    if rec.get("reviewer_note"):
        st.info(rec["reviewer_note"])

    with st.expander("خطوات الوكيل (%d)" % len(res.get("steps", []))):
        for s in res.get("steps", []):
            if s["kind"] == "tool":
                st.markdown('<span class="tg-mono">%s.%s()</span> — %.1f ث' % (
                    s.get("agent", ""), s.get("name", ""), s.get("at", 0)), unsafe_allow_html=True)
            else:
                st.caption("%s: %s" % (s.get("agent", ""), s.get("text", "")))
elif res:
    st.warning("التشغيل خلص من غير سجل. جرّب نفس المستندات تاني.")

st.caption("TradeGuard — نسخة الوكيل (Google ADK). الموديل الافتراضي: %s" % os.environ.get("TG_MODEL"))
