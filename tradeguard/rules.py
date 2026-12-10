"""TradeGuard rule engine — deterministic. The model never decides pass/fail.

Ported from the published V14 (Code.gs evaluate_ + Rules.gs) so the agent and the
frozen web app agree on every case. Every finding carries its evidence spans.
"""
import re
from datetime import datetime

RULES = {
    "R-01": dict(group="tolerance", status="HEURISTIC", note="Our matching tolerance, not a customs rule"),
    "R-02": dict(group="tolerance", status="HEURISTIC", note="Our matching tolerance, not a customs rule"),
    "R-03": dict(group="required_docs", status="VERIFIED"),
    "R-04": dict(group="required_docs", status="VERIFIED"),
    "R-05": dict(group="required_docs", status="VERIFIED"),
    "R-06": dict(group="required_docs", status="DECLARED_NOT_CITED",
                 note="Plausible in practice, but the cited source does not name a bill of lading"),
    "R-07": dict(group="required_docs", status="VERIFIED"),
    "R-08": dict(group="required_docs", status="VERIFIED"),
    "R-09": dict(group="required_docs", status="VERIFIED"),
    "R-10": dict(group="required_docs", status="DECLARED_NOT_CITED",
                 note="Plausible in practice, but the cited source does not name an air waybill"),
    "R-11": dict(group="route_docs", status="VERIFIED"),
    "R-12": dict(group="hs_lengths", status="HEURISTIC"),
    "R-13": dict(group="hs_lengths", status="VERIFIED"),
    "R-14": dict(group="hs_lengths", status="VERIFIED"),
    "R-15": dict(group="critical_fields", status="HEURISTIC"),
    "R-16": dict(group="critical_fields", status="HEURISTIC"),
    "R-17": dict(group="critical_fields", status="HEURISTIC"),
    "R-18": dict(group="critical_fields", status="HEURISTIC"),
    "R-19": dict(group="critical_fields", status="HEURISTIC"),
    "R-20": dict(group="critical_fields", status="HEURISTIC"),
}

CRITICAL_FIELDS = {
    "COMMERCIAL_INVOICE": ("R-15", "invoice_number,doc_date,seller_name,buyer_name,currency,total_value,description,quantity"),
    "PACKING_LIST": ("R-16", "packages,gross_weight,net_weight"),
    "CERTIFICATE_OF_ORIGIN": ("R-17", "origin_country,exporter"),
    "BILL_OF_LADING": ("R-18", "packages,gross_weight"),
    "AIR_WAYBILL": ("R-19", "packages,gross_weight"),
    "SABER_CERTIFICATE": ("R-20", "certificate_no"),
}

DOC_LABEL = {
    "COMMERCIAL_INVOICE": "Commercial Invoice", "PACKING_LIST": "Packing List",
    "CERTIFICATE_OF_ORIGIN": "Certificate of Origin", "BILL_OF_LADING": "Bill of Lading",
    "AIR_WAYBILL": "Air Waybill", "SABER_CERTIFICATE": "SABER Certificate", "OTHER": "Other document",
}

FIELD_LABEL = {
    "invoice_number": "Invoice number", "doc_date": "Document date", "seller_name": "Seller / Exporter",
    "buyer_name": "Buyer", "consignee": "Consignee", "currency": "Currency", "total_value": "Total value",
    "unit_price": "Unit price", "description": "Description of goods", "quantity": "Quantity",
    "packages": "Packages", "gross_weight": "Gross weight", "net_weight": "Net weight",
    "origin_country": "Country of origin", "exporter": "Exporter", "certificate_no": "Certificate number",
    "hs_code": "HS code", "carrier": "Carrier", "shipment_date": "Shipment date",
    "port_of_loading": "Port of loading", "port_of_discharge": "Port of discharge",
}


def num_(v):
    if v is None:
        return None
    s = str(v)
    s = s.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")).replace(",", "").replace(" ", "")
    m = re.search(r"-?\d+(\.\d+)?", s)
    return float(m.group(0)) if m else None


def country_(v):
    s = str(v or "").lower()
    if re.search(r"china|^cn$|\bcn\b|صين", s):
        return "CN"
    if re.search(r"uae|emirat|dubai|\bae\b|امارات|دبي", s):
        return "AE"
    if re.search(r"saudi|ksa|\bsa\b|سعود", s):
        return "SA"
    if re.search(r"egypt|\beg\b|مصر", s):
        return "EG"
    if re.search(r"india|\bin\b|هند", s):
        return "IN"
    return s.upper()[:8] if s else ""


def norm_name(s):
    return re.sub(r"[^a-z\u0621-\u064a0-9]", "", str(s or "").lower())


def refine_type(doc):
    """Content-based type stabilisation (V14 rule): evidence beats the model's label."""
    t = str(doc.get("doc_type") or "OTHER").upper()
    keys, blob = set(), []
    for f in doc.get("fields", []):
        keys.add(f.get("key", ""))
        blob.append(f"{f.get('key','')} {f.get('value','')} {f.get('quote','')}")
    s = " ".join(blob).lower()
    coo_title = bool(re.search(r"certificate of origin|شهادة منشأ|شهاده منشا|شهادة المنشأ", s))
    coo_shape = "certificate_no" in keys and "origin_country" in keys and (
        "exporter" in keys or "seller_name" in keys)
    if (coo_title or coo_shape) and t != "CERTIFICATE_OF_ORIGIN":
        return "CERTIFICATE_OF_ORIGIN"
    if t == "OTHER":
        if "total_value" in keys and ("invoice_number" in keys or "unit_price" in keys):
            return "COMMERCIAL_INVOICE"
        if re.search(r"bill of lading|b/l no|port of discharge", s):
            return "BILL_OF_LADING"
        if re.search(r"air waybill|awb no", s):
            return "AIR_WAYBILL"
        if "packages" in keys and ("gross_weight" in keys or "net_weight" in keys):
            return "PACKING_LIST"
        if "origin_country" in keys and ("exporter" in keys or "seller_name" in keys):
            return "CERTIFICATE_OF_ORIGIN"
    return t


def _spans(docs, key, types=None):
    out = []
    for d in docs:
        if types and d["type"] not in types:
            continue
        for f in d.get("fields", []):
            if f.get("key") == key:
                out.append({"type": d["type"], "n": num_(f.get("value")), "raw": f.get("value"),
                            "doc": d["name"], "page": f.get("page"), "quote": f.get("quote")})
    return out


def _first(docs, key):
    for d in docs:
        for f in d.get("fields", []):
            if f.get("key") == key:
                return {"type": d["type"], "raw": f.get("value"), "n": num_(f.get("value")),
                        "doc": d["name"], "page": f.get("page"), "quote": f.get("quote")}
    return None


def evaluate(docs, meta):
    if not isinstance(meta, dict):
        meta = {}
    """docs: [{name, doc_type, fields:[{key,value,page,quote,confidence}], error?}]
    meta: {role,direction,origin,destination,mode,product,hs_code}
    Returns findings with evidence, a summary, and a verdict."""
    for d in docs:
        if not d.get("error"):
            d["type"] = refine_type(d)
        else:
            d["type"] = None

    findings = []

    def add(check, result, detail, rule_id="", evidence=None):
        r = RULES.get(rule_id, {})
        findings.append({"check": check, "result": result, "detail": detail, "rule_id": rule_id,
                         "rule_status": r.get("status", "OURS"), "rule_note": r.get("note", ""),
                         "evidence": evidence or []})

    mode = "AIR" if re.search(r"air", str(meta.get("mode", "")), re.I) else (
        "SEA" if re.search(r"sea", str(meta.get("mode", "")), re.I) else "LAND")
    present = {d["type"] for d in docs if d.get("type") and not d.get("error")}
    unread = [d["name"] for d in docs if d.get("error")]
    untyped = [d["name"] for d in docs if not d.get("error") and (not d.get("type") or d["type"] == "OTHER")]

    # 1) required documents
    required = [("COMMERCIAL_INVOICE", "R-03"), ("PACKING_LIST", "R-04"), ("CERTIFICATE_OF_ORIGIN", "R-05")]
    if mode == "SEA":
        required.append(("BILL_OF_LADING", "R-06"))
    if mode == "AIR":
        required.append(("AIR_WAYBILL", "R-10"))
    for doc, rid in required:
        label = DOC_LABEL[doc]
        if doc in present:
            ev = [{"doc": d["name"], "page": None, "quote": f"classified as {label}"}
                  for d in docs if d.get("type") == doc]
            add(f"Required document — {label}", "PASS", "Received and read.", rid, ev)
        elif unread:
            add(f"Required document — {label}", "REVIEW",
                f"Couldn't confirm: couldn't read {', '.join(unread)}, retry.", rid)
        elif untyped:
            add(f"Required document — {label}", "REVIEW",
                f"Couldn't confirm: couldn't classify {', '.join(untyped)} as {label}, retry.", rid)
        else:
            add(f"Required document — {label}", "FAIL", "Not attached with this submission.", rid)
    for n in unread:
        add(f"Document could not be read — {n}", "REVIEW", f"Couldn't read {n}, retry.")
    for n in untyped:
        add(f"Document type not recognised — {n}", "REVIEW",
            f"Couldn't classify {n}; the required-document check treats it as unconfirmed, not missing.")

    # 2) route documents
    if country_(meta.get("destination")) == "SA":
        if "SABER_CERTIFICATE" in present:
            add("SABER certificate for the Saudi market", "PASS", "Certificate attached.", "R-11")
        elif unread:
            add("SABER certificate for the Saudi market", "REVIEW",
                f"Couldn't confirm: couldn't read {', '.join(unread)}, retry.", "R-11")
        else:
            add("SABER certificate for the Saudi market", "FAIL",
                "Goods entering Saudi Arabia need a SABER shipment certificate. None attached.", "R-11")

    # 3) critical fields per document type
    for doc_type, (rid, keys) in CRITICAL_FIELDS.items():
        if doc_type not in present:
            continue
        want = [k.strip() for k in keys.split(",")]
        have = {f.get("key") for d in docs if d.get("type") == doc_type for f in d.get("fields", [])}
        missing = [FIELD_LABEL.get(k, k) for k in want if k not in have]
        if missing:
            add(f"Key fields — {DOC_LABEL[doc_type]}", "REVIEW",
                "Not found on the document: " + ", ".join(missing) + ".", rid)
        else:
            add(f"Key fields — {DOC_LABEL[doc_type]}", "PASS", f"All key fields read: {len(want)}.", rid)

    # 4) gross weight across every document
    gw = [x for x in _spans(docs, "gross_weight") if x["n"] is not None]
    per_doc, glist = {}, []
    for x in gw:
        if x["type"] not in per_doc:
            per_doc[x["type"]] = x
            glist.append(x)
    if len(glist) >= 2:
        lo = min(glist, key=lambda x: x["n"])
        hi = max(glist, key=lambda x: x["n"])
        pct = (hi["n"] - lo["n"]) / lo["n"] * 100 if lo["n"] else 100.0
        allw = "; ".join(f"{DOC_LABEL[x['type']]} says {x['raw']}" for x in glist)
        ev = [{"doc": x["doc"], "page": x["page"], "quote": x["quote"]} for x in glist]
        if pct > 0.5:
            add("Gross weight agrees across documents", "FAIL",
                f"{allw} — a {round(pct,1)}% difference between the lowest and the highest. "
                "The documents contradict each other.", "R-01", ev)
        else:
            add("Gross weight agrees across documents", "PASS", f"{allw} — within tolerance.", "R-01", ev)
    elif len(glist) == 1:
        add("Gross weight agrees across documents", "REVIEW",
            f"Only one document states a gross weight ({glist[0]['raw']}).", "R-01",
            [{"doc": glist[0]["doc"], "page": glist[0]["page"], "quote": glist[0]["quote"]}])

    nw = _first(docs, "net_weight")
    if nw and nw["n"] is not None:
        own = per_doc.get(nw["type"]) or (glist[0] if glist else None)
        if own:
            ev = [{"doc": nw["doc"], "page": nw["page"], "quote": nw["quote"]},
                  {"doc": own["doc"], "page": own["page"], "quote": own["quote"]}]
            if nw["n"] > own["n"]:
                add("Net weight is not above gross weight", "FAIL",
                    f"{DOC_LABEL[nw['type']]}: net weight {nw['raw']} is above the gross weight on the "
                    f"same document ({own['raw']}).", "R-01", ev)
            else:
                add("Net weight is not above gross weight", "PASS",
                    f"{DOC_LABEL[nw['type']]}: net {nw['raw']} ≤ gross {own['raw']}.", "R-01", ev)

    # 5) quantity
    qs = [x for x in _spans(docs, "quantity") if x["n"] is not None]
    if len(qs) >= 2:
        q1, q2 = qs[0], qs[1]
        ev = [{"doc": q1["doc"], "page": q1["page"], "quote": q1["quote"]},
              {"doc": q2["doc"], "page": q2["page"], "quote": q2["quote"]}]
        if abs(q1["n"] - q2["n"]) > 0.001:
            add("Quantity agrees across documents", "FAIL",
                f"{DOC_LABEL[q1['type']]} says {q1['raw']} while {DOC_LABEL[q2['type']]} says {q2['raw']}.",
                "R-01", ev)
        else:
            add("Quantity agrees across documents", "PASS", f"{q1['raw']} on both documents.", "R-01", ev)

    # 5b) packages
    pk = [x for x in _spans(docs, "packages") if x["n"] is not None]
    pl = next((x for x in pk if x["type"] == "PACKING_LIST"), None)
    bl = next((x for x in pk if x["type"] in ("BILL_OF_LADING", "AIR_WAYBILL")), None)
    if pl and bl:
        ev = [{"doc": pl["doc"], "page": pl["page"], "quote": pl["quote"]},
              {"doc": bl["doc"], "page": bl["page"], "quote": bl["quote"]}]
        if abs(pl["n"] - bl["n"]) > 0.001:
            add("Packages agree across documents", "FAIL",
                f"{DOC_LABEL[pl['type']]} says {pl['raw']} packages but {DOC_LABEL[bl['type']]} says "
                f"{bl['raw']} packages. The two documents contradict each other.", "R-01", ev)
        else:
            add("Packages agree across documents", "PASS", f"{pl['raw']} packages on both documents.", "R-01", ev)

    # 6) invoice total = unit price × quantity
    tot, up = _first(docs, "total_value"), _first(docs, "unit_price")
    if tot and up and qs:
        t, u, q = tot["n"], up["n"], qs[0]["n"]
        if t is not None and u is not None and q:
            calc = u * q
            ev = [{"doc": tot["doc"], "page": tot["page"], "quote": tot["quote"]},
                  {"doc": up["doc"], "page": up["page"], "quote": up["quote"]}]
            if abs(calc - t) > 0.01:
                add("Invoice total matches unit price × quantity", "REVIEW",
                    f"Total {tot['raw']} vs {up['raw']} × {q:g} = {round(calc,2)}.", "R-02", ev)
            else:
                add("Invoice total matches unit price × quantity", "PASS",
                    "Total matches the line calculation.", "R-02", ev)

    # 7) dates
    inv_d, ship_d = _first(docs, "doc_date"), _first(docs, "shipment_date")
    if inv_d and ship_d:
        def parse(v):
            try:
                return datetime.fromisoformat(str(v)[:10])
            except Exception:
                return None
        d1, d2 = parse(inv_d["raw"]), parse(ship_d["raw"])
        if d1 and d2:
            ev = [{"doc": inv_d["doc"], "page": inv_d["page"], "quote": inv_d["quote"]},
                  {"doc": ship_d["doc"], "page": ship_d["page"], "quote": ship_d["quote"]}]
            if d1 > d2:
                add("Invoice date is not after the shipment date", "FAIL",
                    f"Invoice dated {inv_d['raw']} but shipment {ship_d['raw']}.", "R-01", ev)
            else:
                add("Invoice date is not after the shipment date", "PASS",
                    f"{inv_d['raw']} ≤ {ship_d['raw']}.", "R-01", ev)

    # 8) consignee vs buyer
    buyer, cons = _first(docs, "buyer_name"), _first(docs, "consignee")
    if buyer and cons:
        nb, nc = norm_name(buyer["raw"]), norm_name(cons["raw"])
        ev = [{"doc": buyer["doc"], "page": buyer["page"], "quote": buyer["quote"]},
              {"doc": cons["doc"], "page": cons["page"], "quote": cons["quote"]}]
        if nb and nc and nb != nc and nc not in nb and nb not in nc:
            add("Consignee matches the invoice buyer", "REVIEW",
                f"Invoice buyer \"{buyer['raw']}\" vs consignee \"{cons['raw']}\".", "R-01", ev)
        else:
            add("Consignee matches the invoice buyer", "PASS", "Same party on both documents.", "R-01", ev)

    # 9) country of origin
    orig = _spans(docs, "origin_country")
    if orig:
        form_c = country_(meta.get("origin"))
        bad, seen = [], {}
        for o in orig:
            c = country_(o["raw"])
            if form_c and c and c != form_c:
                bad.append(f"{DOC_LABEL[o['type']]} says \"{o['raw']}\" while the form says \"{meta.get('origin')}\"")
            if c:
                seen.setdefault(c, []).append(f"{DOC_LABEL[o['type']]} ({o['raw']})")
        ev = [{"doc": o["doc"], "page": o["page"], "quote": o["quote"]} for o in orig]
        if bad:
            add("Country of origin matches the submission", "FAIL", " | ".join(bad) + ".", "R-01", ev)
        elif len(seen) > 1:
            add("Country of origin matches the submission", "FAIL",
                "Documents disagree on the country of origin: " +
                " vs ".join(", ".join(v) for v in seen.values()) + ".", "R-01", ev)
        else:
            add("Country of origin matches the submission", "PASS", f"{orig[0]['raw']}.", "R-01", ev)

    # 10) HS code length
    hs = str(meta.get("hs_code") or "")
    if hs:
        digits = re.sub(r"\D", "", hs)
        if len(digits) in (6, 8, 12):
            rid = {6: "R-12", 8: "R-13", 12: "R-14"}[len(digits)]
            add("HS code length is a recognised level", "PASS", f"{len(digits)} digits — accepted level.", rid)
        else:
            add("HS code length is a recognised level", "REVIEW", f"{len(digits)} digits — not 6, 8 or 12.", "R-12")

    p = sum(1 for f in findings if f["result"] == "PASS")
    fa = sum(1 for f in findings if f["result"] == "FAIL")
    rv = sum(1 for f in findings if f["result"] == "REVIEW")
    verdict = "HUMAN REVIEW REQUIRED" if (unread or fa or rv) else "PRELIMINARY READY"
    return {
        "findings": findings,
        "summary": {"pass": p, "fail": fa, "review": rv, "total": len(findings),
                    "verified": sum(1 for f in findings if f["rule_status"] == "VERIFIED"),
                    "heuristic": sum(1 for f in findings if f["rule_status"] == "HEURISTIC"),
                    "declared": sum(1 for f in findings if f["rule_status"] == "DECLARED_NOT_CITED")},
        "verdict": verdict,
    }
