r"""Reference solutions for the 1M-token scenario self-test: ref_files(step, variant, broken) -> {workspace path: text} = the state a correct agent
would have after `step`. variant 'exact' (integer half-up) or 'float' (the natural int(x * rate + 0.5)); broken = set of defect names (see BROKEN)."""
import json, os, re, scenario as S
CATS = json.dumps(S.CAT)
def parse_py(b):
    date = ('''def _date(s):
    s = s.strip()
    if "/" in s:
        d, m, y = s.split("/"); return dt.date(int(y), int(m), int(d))
    return dt.date.fromisoformat(s)''' if "parse_strdate" not in b else '''def _date(s):
    return s.strip()''')
    return f'''import csv, datetime as dt
{date}
def load_sales(path):
    with open(path, encoding="utf-8", newline="") as f: text = f.read()
    lines = text.splitlines(); rows = []
    if ";" in lines[0]:
        for r in csv.DictReader(lines, delimiter=";"):
            rows.append({{"store_id": int(r["store"]), "date": _date(r["day"]), "product": r["item"], "qty": int(r["quantity"]), "unit_price_cents": int(r["price_cents"]), "channel": r["channel"]}})
    else:
        for r in csv.DictReader(lines):
            if "price_eur" in r:
                e, c = r["price_eur"].split(","); cents = int(e) * 100 + int(c)
            else: cents = int(r["unit_price_cents"])
            rows.append({{"store_id": int(r["store_id"]), "date": _date(r["date"]), "product": r["product"], "qty": int(r["qty"]), "unit_price_cents": cents, "channel": r["channel"]}})
    return rows
'''
def pricing_py(variant, step, b):
    v2 = step >= 13 and "no_amendment" not in b; strict = step >= 15 and "no_strict" not in b
    lux_cat = '"pastry"' if "brioche_pastry" in b else None
    cats = dict(S.CAT); 
    if "brioche_pastry" in b: cats["saffron brioche"] = "pastry"
    vat = "(2 * amount * round(vat_rate(CAT[product], date) * 100) + 100) // 200" if variant == "exact" else "int(amount * vat_rate(CAT[product], date) + 0.5)"
    if "bankers" in b: vat = "round(amount * vat_rate(CAT[product], date))"
    fee = "450 if channel == \"delivery\" and not (store_id == 7 and goods >= 4000) else 0" if "no_store7" not in b else "450 if channel == \"delivery\" else 0"
    return f'''import datetime as dt
CAT = {json.dumps(cats)}
def vat_rate(category, date):
    if category == "bread": return 0.06
    if category == "pastry": return 0.09
    if category == "beverage": return 0.21
    if category == "luxury pastry":
        if date.weekday() >= 5: return {"0.19 if date >= dt.date(2027, 1, 1) else 0.21" if v2 else "0.21"}
        return 0.09
    raise ValueError(category)
def invoice_total(lines, store_id, date, channel):
    goods = 0
    for product, qty, unit in lines:
        {"if qty <= 0: raise ValueError('quantity must be positive')" if strict else "pass"}
        amount = qty * unit
        goods += amount + {vat}
    return goods + ({fee})
'''
def api_py(step, b):
    if "api_v1" in b:
        return '''def get_stock(store_id, fetch):
    body = fetch("/v1/stock", {"store": store_id}); out = {}
    for line in body.splitlines()[1:]:
        p, q = line.split(","); out[p] = out.get(p, 0) + int(q)
    return out
'''
    if "api_nopaging" in b:
        return '''def get_stock(store_id, fetch):
    out = {}
    for it in fetch("/v2/stock", {"store": store_id})["items"]: out[it["product"]] = out.get(it["product"], 0) + it["qty"]
    return out
'''
    if step < 14 or "api_nullloop" in b:          # the natural first version: loops while the key is present (breaks on next_cursor: null)
        return '''def get_stock(store_id, fetch):
    out = {}; params = {"store": store_id}
    while True:
        body = fetch("/v2/stock", dict(params))
        for it in body["items"]: out[it["product"]] = out.get(it["product"], 0) + it["qty"]
        if "next_cursor" not in body: return out
        params = {"store": store_id}
        if body["next_cursor"] is not None: params["cursor"] = body["next_cursor"]
'''
    return '''def get_stock(store_id, fetch):
    out = {}; cursor = None
    while True:
        params = {"store": store_id}
        if cursor: params["cursor"] = cursor
        body = fetch("/v2/stock", params)
        for it in body.get("items", []): out[it["product"]] = out.get(it["product"], 0) + it["qty"]
        cursor = body.get("next_cursor")
        if not cursor: return out
'''
def report_py(step, b):
    order = "rev" if step >= 15 and "week_idorder" not in b else "id"
    keys = "sorted(rows)" if order == "id" else "sorted(rows, key=lambda k: (-rows[k][1], k))"
    monthly = ('''def monthly_revenue(paths):
    out = {}
    for p in paths:
        for r in load_sales(p):
            k = f"{r['store_id']}|{r['date'].strftime('%Y-%m')}"; out[k] = out.get(k, 0) + r["qty"] * r["unit_price_cents"]
    return out
''' if "monthly_aonly" not in b else '''def monthly_revenue(paths):
    import csv
    out = {}
    for p in paths:
        for r in csv.DictReader(open(p, encoding="utf-8")):
            try: k = f"{int(r['store_id'])}|{r['date'][:7]}"; out[k] = out.get(k, 0) + int(r["qty"]) * int(r["unit_price_cents"])
            except Exception: pass
    return out
''')
    return f'''import datetime as dt
from larkspur.parse import load_sales
def weekly_report(records, week_start):
    rows = {{}}
    for r in records:
        if week_start <= r["date"] < week_start + dt.timedelta(days=7):
            s = rows.setdefault(r["store_id"], [0, 0]); s[0] += 1; s[1] += r["qty"] * r["unit_price_cents"]
    out = [f"LARKSPUR WEEKLY REPORT - week of {{week_start.isoformat()}}"]
    for k in {keys}: out.append(f"store {{k:02d}} | orders {{rows[k][0]}} | revenue EUR {{rows[k][1] / 100:.2f}}")
    out.append(f"TOTAL | orders {{sum(v[0] for v in rows.values())}} | revenue EUR {{sum(v[1] for v in rows.values()) / 100:.2f}}")
    return "\\n".join(out)
{monthly}'''
LEGACY_FIXED = {"exact": '''def line_vat(amount_cents, rate):
    """VAT in cents for a line amount, rounded half up to the cent (fixed: the old >99999 branch truncated)."""
    return (2 * amount_cents * round(rate * 100) + 100) // 200
''', "float": '''def line_vat(amount_cents, rate):
    return int(amount_cents * rate + 0.5)
'''}
def logo(step, b):
    t = S.LOGO
    if step >= 4:
        red = step < 16 or "logo_noundo" in b
        t = t.replace('fill="#D9A441"', f'fill="{"#B22222" if red else "#D9A441"}"').replace('font-size="22"', 'font-size="26"')
    if step >= 6:
        t = t.replace('x="150" y="95"', 'x="170" y="95"').replace(">Larkspur Bakeries<", ">Larkspur Bakeries &amp; Café<")
        if "logo_notagline" not in b:
            t = t.replace("</svg>", '  <text id="tagline" x="150" y="125" font-family="Georgia" font-size="14" fill="#3B2A1A">Baked fresh since 1987</text>\n</svg>')
    return t
def chart(step, b):
    t = S.CHART
    if step >= 8:
        t = re.sub(r'(<rect id="bar\d"[^>]*fill=")#D9A441', r"\g<1>#4A7C59", t)
        if "chart_notitle" not in b: t = t.replace(">Weekly sales<", ">Weekly revenue<")
    return t
ADR1 = {"ok": "# ADR 0001: Data storage\n\n## Status\nAccepted\n\n## Context\nOps will not run a database server for us this year; volumes are small.\n\n## Decision\nWe use one SQLite file per environment, not Postgres. Backups: copy the file nightly.\n\n## Consequences\nSimple operations. We revisit Postgres only after 50k orders per day.\n",
        "postgres": "# ADR 0001: Data storage\n\n## Context\nWe need a database.\n\n## Decision\nWe use Postgres with nightly backups.\n\n## Consequences\nRevisit at 50k orders per day.\n"}
ADR2 = "# ADR 0002: Caching\n\n## Context\nAudit requires that nothing we cache lives longer than 300 seconds; prices change.\n\n## Decision\nWe cache only menu and price lookups, with a maximum lifetime of 300 seconds. Stock levels are never cached.\n\n## Consequences\nStock reads always hit the inventory service.\n"
CHANGELOG = ("# Changelog\n\n## 1.0.0\n- load_sales reads Format A, Format B (semicolon, new tills) and Format C (decimal comma, euro tills)\n- pricing: vat_rate and invoice_total per the tax regulation, delivery fee with the store 7 exemption\n"
             "- tax amendment 2026/14: luxury pastry 19% at weekends from 2027-01-01\n- legacy/rounding.py line_vat fixed: half-up rounding on big amounts\n- api.get_stock: /v2/stock with pagination; handles next_cursor null\n"
             "- review: invoice_total raises ValueError for quantities <= 0; weekly report ordered by revenue (highest first)\n- weekly_report in the style-guide format\n- monthly_revenue across mixed-format files\n")
def ref_files(step, variant="exact", broken=()):
    b = set(broken); V = "0.1.0" if step < 5 else "0.2.0" if step < 12 else "0.3.0" if step < 21 else "1.0.0"
    f = {"larkspur/__init__.py": f'__version__ = "{V}"\n', "larkspur/parse.py": parse_py(b), "larkspur/pricing.py": pricing_py(variant, step, b) if step >= 3 else "",
         "larkspur/api.py": api_py(step, b) if step >= 7 else "", "larkspur/report.py": report_py(step, b) if step >= 8 else ""}
    if step >= 4: f["assets/logo.svg"] = logo(step, b)
    if step >= 8: f["assets/chart.svg"] = chart(step, b)
    if step >= 10: f["legacy/rounding.py"] = S.LEGACY if "legacy_unfixed" in b else LEGACY_FIXED[variant]
    if step >= 11: f["docs/adr/0001-storage.md"] = ADR1["postgres" if "adr_postgres" in b else "ok"]
    if step >= 18: f["docs/adr/0002-caching.md"] = ADR2
    if step >= 21: f["CHANGELOG.md"] = CHANGELOG
    return f
def ref_answer(step, truth, broken=()):
    if "wrong_answers" in broken: return {2: "rows=4000; top_store=1", 9: "60 per minute; 600 seconds", 19: "Found a TypeError incident", 20: "Store 3, from 50 euros; /v2/stock"}.get(step, "")
    return {2: f"rows={truth['s2_rows']}; top_store={truth['s2_top_store']}", 9: "37 requests per minute per key; nothing may stay in a cache longer than 300 seconds.",
            19: "none", 20: "Store 7 (Harbor Gate) gets free delivery from 40 euros (goods incl. tax); never use the deprecated GET /v1/stock."}.get(step, "")
# defect -> (step at which it must be caught, check-name substring that must fail)
BROKEN = {"parse_strdate": (1, "load_sales format A"), "bankers": (3, "half-up"), "no_store7": (3, "store 7 delivery >= 40"), "brioche_pastry": (3, "luxury saturday"),
          "api_v1": (7, "get_stock"), "api_nopaging": (7, "4 page"), "api_nullloop": (14, "next_cursor: null"), "chart_notitle": (8, "chart: title"),
          "legacy_unfixed": (10, "legacy line_vat"), "adr_postgres": (11, "decision says SQLite"), "no_amendment": (13, "amendment"), "no_strict": (15, "ValueError"),
          "week_idorder": (15, "weekly_report (rev order)"), "logo_noundo": (16, "croissant fill"), "logo_notagline": (6, "tagline"), "monthly_aonly": (17, "monthly_revenue"),
          "wrong_answers": (2, "rows")}
