"""Agent tools. Least privilege: read files, run the rule engine, check citations, save a record.
No tool sends, files, pays or posts anything."""
import json
import os

from . import reader, rules

STORE = {}


def _case(case_id):
    return STORE.setdefault(case_id, {"docs": [], "meta": {}, "result": None, "record": None})


def open_case(case_id: str, meta_json: str) -> dict:
    """Start a case. meta_json holds role, direction, origin, destination, mode, product, hs_code."""
    c = _case(case_id)
    try:
        c["meta"] = json.loads(meta_json) if meta_json else {}
    except Exception as e:
        return {"ok": False, "error": f"meta_json is not valid JSON: {e}"}
    if not isinstance(c["meta"], dict):
        c["meta"] = {}
    return {"ok": True, "case_id": case_id, "meta": c["meta"]}


def read_document(case_id: str, file_path: str) -> dict:
    """Read one shipment document (PDF or image) and store the fields it states, each with page and quote."""
    c = _case(case_id)
    if not os.path.exists(file_path):
        return {"ok": False, "error": f"file not found: {file_path}"}
    if any(d["name"] == os.path.basename(file_path) for d in c["docs"]):
        return {"ok": True, "already_read": os.path.basename(file_path)}
    doc = reader.read_document(file_path)
    c["docs"].append(doc)
    if doc.get("error"):
        return {"ok": True, "name": doc["name"], "read": False, "error": doc["error"],
                "note": "the document exists but could not be read; say so, do not call it missing"}
    return {"ok": True, "name": doc["name"], "doc_type": doc["doc_type"],
            "fields": len(doc["fields"]), "stored": True}


def run_checks(case_id: str) -> dict:
    """Apply the 20 rules to everything read so far. This decides pass/fail, not you."""
    c = _case(case_id)
    if not c["docs"]:
        return {"ok": False, "error": "no documents read yet"}
    res = rules.evaluate(c["docs"], c["meta"])
    c["result"] = res
    return {"ok": True, "verdict": res["verdict"], "summary": res["summary"],
            "findings": [{"check": f["check"], "result": f["result"], "detail": f["detail"],
                          "rule": f["rule_id"], "rule_status": f["rule_status"],
                          "evidence": len(f["evidence"])} for f in res["findings"]]}


def check_citations(case_id: str) -> dict:
    """Self-check: every finding must carry at least one document, page and quote."""
    c = _case(case_id)
    if not c["result"]:
        return {"ok": False, "error": "run_checks has not been called yet"}
    absent = ("Required document", "could not be read")
    bad = [f["check"] for f in c["result"]["findings"]
           if f["result"] != "PASS" and not f["evidence"]
           and not any(a in f["check"] for a in absent)]
    docs_without_type = [d["name"] for d in c["docs"] if not d.get("error") and d.get("doc_type") == "OTHER"]
    return {"ok": True, "findings_without_evidence": bad,
            "absence_findings": [f["check"] for f in c["result"]["findings"]
                                 if f["result"] != "PASS" and not f["evidence"]
                                 and any(a in f["check"] for a in absent)],
            "documents_unclassified": docs_without_type,
            "pass": len(bad) == 0,
            "note": "a finding without a document, page and quote cannot be shown to a reviewer"}


def save_record(case_id: str, reviewer_note: str = "") -> dict:
    """Close the case and hand it to the human reviewer. Nothing is sent anywhere."""
    c = _case(case_id)
    if not c["result"]:
        return {"ok": False, "error": "nothing to save"}
    c["record"] = {"case_id": case_id, "meta": c["meta"], "verdict": c["result"]["verdict"],
                   "summary": c["result"]["summary"], "findings": c["result"]["findings"],
                   "documents": [{"name": d["name"], "doc_type": d.get("doc_type"), "error": d.get("error")}
                                 for d in c["docs"]],
                   "reviewer_note": reviewer_note, "status": "AWAITING_REVIEW"}
    return {"ok": True, "status": "AWAITING_REVIEW", "verdict": c["record"]["verdict"]}


def get_record(case_id: str) -> dict:
    return _case(case_id).get("record") or {}
