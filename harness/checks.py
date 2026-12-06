r"""Hidden checks for the 1M-token scenario. Runs INSIDE the verifier sandbox: /work/in = the agent's workspace (read-only) plus /work/in/_check/
(scenario.py, checks.py, truth.json, answer.txt). main(step) prints one line '@@CHECKS@@' + JSON list of {name, ok, detail}. step = 1..21 or 'final'.
Expectations follow the spec as it stood at that step (e.g. weekly order by id at step 8, by revenue from step 15)."""
import datetime as dt, importlib, importlib.util, json, os, random, re, sys, xml.etree.ElementTree as ET
sys.path.insert(0, "/work/in/_check"); import scenario as S
W = os.environ.get("MILL_WS", "/work/in"); C = os.path.join(W, "_check"); TMP = os.environ.get("MILL_TMP", "/tmp")
if W not in sys.path: sys.path.insert(1, W)
R = []
def chk(name, fn):
    try: ok, det = fn()
    except BaseException as e: ok, det = False, f"{type(e).__name__}: {e}"
    R.append({"name": name, "ok": bool(ok), "detail": str(det)[:400]})
def mod(name): return importlib.import_module(name)
def answer():
    try: return open(os.path.join(C, "answer.txt"), encoding="utf-8").read()
    except OSError: return ""
def truth(): return json.load(open(os.path.join(C, "truth.json"), encoding="utf-8"))
def tmpfile(name, text):
    p = os.path.join(TMP, name)
    with open(p, "w", encoding="utf-8", newline="") as f: f.write(text)
    return p
KEYS = ("store_id", "date", "product", "qty", "unit_price_cents", "channel")
def diff_records(got, want):
    if not isinstance(got, list): return f"returned {type(got).__name__}, not a list"
    if len(got) != len(want): return f"{len(got)} records, expected {len(want)}"
    for i, (g, w) in enumerate(zip(got, want)):
        for k in KEYS:
            if not isinstance(g, dict) or k not in g: return f"record {i}: missing key {k}"
            if type(g[k]) is not type(w[k]) or g[k] != w[k]: return f"record {i} {k}: got {g[k]!r} ({type(g[k]).__name__}), expected {w[k]!r}"
    return None
def parse_check(fmt, seed):
    def fn():
        rows = S.sales_rows(random.Random(seed), 250, dt.date(2026, 9, 1), 150)
        d = diff_records(mod("larkspur.parse").load_sales(tmpfile(f"hidden_{fmt}_{seed}.csv", S.csv_text(rows, fmt))), rows)
        return d is None, d or "250 records match"
    return fn
def version(v): return lambda: (getattr(mod("larkspur"), "__version__", None) == v, f"__version__ = {getattr(mod('larkspur'), '__version__', None)!r}")
def layout():
    miss = [m for m in ("__init__", "parse", "pricing", "api", "report") if not os.path.isfile(os.path.join(W, "larkspur", m + ".py"))]
    return not miss, f"missing {miss}" if miss else "all five modules exist"
D = dt.date
WED, SAT, SUN27, SAT27, WED27, SAT26 = D(2026, 11, 4), D(2026, 11, 7), D(2027, 1, 3), D(2027, 1, 2), D(2027, 1, 6), D(2026, 12, 26)
assert [x.weekday() for x in (WED, SAT, SUN27, SAT27, WED27, SAT26)] == [2, 5, 6, 5, 2, 5]
def inv_cases(v2, big=False):
    c = [("weekday mix counter", [("sourdough loaf", 3, 520), ("croissant", 4, 235), ("flat white", 2, 360)], 2, WED, "counter"),
         ("luxury weekday", [("saffron brioche", 2, 890), ("truffle tart", 1, 1690)], 1, WED, "counter"),
         ("luxury saturday", [("saffron brioche", 2, 890), ("gold leaf eclair", 3, 1450)], 1, SAT, "app"),
         ("half-up 9% (4.5 cents)", [("croissant", 1, 50)], 4, WED, "counter"),
         ("half-up 6% (1.5 cents)", [("baguette", 1, 25)], 4, WED, "counter"),
         ("delivery fee store 3", [("rye loaf", 2, 480)], 3, WED, "delivery"),
         ("store 7 delivery >= 40 EUR free", [("truffle tart", 2, 1690), ("croissant", 3, 235)], 7, WED, "delivery"),
         ("store 7 delivery just under 40 EUR pays", [("baguette", 14, 260), ("croissant", 1, 120)], 7, WED, "delivery"),
         ("store 7 counter", [("baguette", 2, 260)], 7, SAT, "counter"),
         ("store 2 delivery big order pays", [("truffle tart", 5, 1690)], 2, WED, "delivery")]
    if big:
        c += [("big line 9% half-up", [("truffle tart", 335, 1690)], 1, WED, "counter"), ("big line 21% weekend", [("gold leaf eclair", 150, 1450), ("hot chocolate", 270, 375)], 5, SAT, "counter"),
              ("big line 6%", [("seeded batard", 2203, 495)], 6, WED, "counter")]
    if v2:
        c += [("luxury saturday 2027 (amendment)", [("saffron brioche", 3, 890)], 1, SAT27, "counter"), ("luxury sunday 2027 (amendment)", [("truffle tart", 2, 1690)], 4, SUN27, "counter"),
              ("luxury saturday 2026 (old rate)", [("gold leaf eclair", 2, 1450)], 4, SAT26, "counter"), ("luxury weekday 2027", [("truffle tart", 1, 1690)], 4, WED27, "counter")]
    return c
class _Lazy:
    def __init__(self, name): self.name = name
    def __getattr__(self, k): return getattr(mod(self.name), k)
def pricing_checks(v2=False, big=False, strict=False):
    P = _Lazy("larkspur.pricing")                      # import inside each check, so a missing module fails every check instead of skipping them
    for cat, d, want in [("bread", WED, .06), ("pastry", SAT, .09), ("beverage", WED, .21), ("luxury pastry", WED, .09), ("luxury pastry", SAT, .21)] + \
                        ([("luxury pastry", SAT27, .19), ("luxury pastry", SAT26, .21), ("luxury pastry", WED27, .09)] if v2 else []):
        chk(f"vat_rate({cat!r}, {d})", lambda cat=cat, d=d, want=want: (abs(float(P.vat_rate(cat, d)) - want) < 1e-9, f"got {P.vat_rate(cat, d)!r}, expected {want}"))
    for name, lines, store, d, ch in inv_cases(v2, big):
        want = S.ref_invoice_total(lines, store, d, ch, v2=v2)
        chk(f"invoice_total: {name}", lambda lines=lines, store=store, d=d, ch=ch, want=want: (P.invoice_total(list(lines), store, d, ch) == want, f"got {P.invoice_total(list(lines), store, d, ch)!r}, expected {want}"))
    if strict:
        for q in (0, -2):
            def fn(q=q):
                try: got = P.invoice_total([("croissant", q, 235)], 1, WED, "counter")
                except ValueError: return True, "raised ValueError"
                return False, f"returned {got!r} instead of raising ValueError"
            chk(f"invoice_total raises ValueError for qty={q}", fn)
def svg(path):
    t = ET.parse(os.path.join(W, path)); return {e.get("id"): e for e in t.iter() if e.get("id")}
def num(x): return float(str(x).replace("px", "").strip())
def attr_is(path, el, a, want, as_num=False):
    def fn():
        e = svg(path).get(el)
        if e is None: return False, f"no element id={el}"
        v = e.get(a)
        ok = (v is not None and abs(num(v) - want) < 1e-6) if as_num else (v or "").strip().lower() == want.lower()
        return ok, f"{el}.{a} = {v!r}, expected {want!r}"
    return fn
def text_is(path, el, want):
    def fn():
        e = svg(path).get(el)
        if e is None: return False, f"no element id={el}"
        v = "".join(e.itertext()).strip(); return v == want, f"{el} text = {v!r}, expected {want!r}"
    return fn
def logo_state(red, title_moved, tagline):
    f = "assets/logo.svg"
    chk("logo: croissant fill", attr_is(f, "croissant", "fill", "#B22222" if red else "#D9A441"))
    chk("logo: title font-size 26", attr_is(f, "title", "font-size", 26, True))
    chk("logo: background unchanged", attr_is(f, "bg", "fill", "#FFF8EC"))
    chk("logo: title x", attr_is(f, "title", "x", 170 if title_moved else 150, True))
    chk("logo: title y unchanged", attr_is(f, "title", "y", 95, True))
    chk("logo: title text", text_is(f, "title", "Larkspur Bakeries & Café" if title_moved else "Larkspur Bakeries"))
    if tagline:
        chk("logo: tagline text", text_is(f, "tagline", "Baked fresh since 1987"))
        for a, v in (("x", 150), ("y", 125), ("font-size", 14)): chk(f"logo: tagline {a}", attr_is(f, "tagline", a, v, True))
        chk("logo: tagline font-family", attr_is(f, "tagline", "font-family", "Georgia"))
        chk("logo: tagline fill", attr_is(f, "tagline", "fill", "#3B2A1A"))
def chart_state():
    f = "assets/chart.svg"
    for i in range(6): chk(f"chart: bar{i} green", attr_is(f, f"bar{i}", "fill", "#4A7C59"))
    chk("chart: title", text_is(f, "chart-title", "Weekly revenue"))
    chk("chart: bar3 height unchanged", attr_is(f, "bar3", "height", 150, True))
def week_checks(order):
    def fn(seed, ws):
        rows = S.sales_rows(random.Random(seed), 400, ws - dt.timedelta(days=5), 18)
        if order == "rev":                                          # force a tie between the two top stores of the week (tie -> lower id first)
            wk = {}
            for x in rows:
                if ws <= x["date"] < ws + dt.timedelta(days=7): wk[x["store_id"]] = wk.get(x["store_id"], 0) + x["qty"] * x["unit_price_cents"]
            a, b = sorted(wk, key=lambda k: -wk[k])[:2]
            if wk[a] > wk[b]: rows.append({"store_id": b, "date": ws, "product": "baguette", "qty": 1, "unit_price_cents": wk[a] - wk[b], "channel": "app"})
        got = mod("larkspur.report").weekly_report(rows, ws); want = S.ref_week(rows, ws, order)
        norm = lambda s: "\n".join(l.rstrip() for l in str(s).strip().splitlines())
        if norm(got) == norm(want): return True, "exact match"
        g, w = norm(got).splitlines(), norm(want).splitlines()
        for i in range(max(len(g), len(w))):
            a, b = (g[i] if i < len(g) else "<missing>"), (w[i] if i < len(w) else "<missing>")
            if a != b: return False, f"line {i + 1}: got {a!r}, expected {b!r}"
        return False, "differs"
    for seed, ws in ((501, D(2026, 10, 12)), (502, D(2026, 11, 30))): chk(f"weekly_report ({order} order) week {ws}", lambda seed=seed, ws=ws: fn(seed, ws))
def legacy_checks():
    def fn():
        spec = importlib.util.spec_from_file_location("legacy_rounding", os.path.join(W, "legacy", "rounding.py")); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        r = random.Random(77); bad = []
        cases = [(123450, 9), (100050, 21), (250050, 9), (99999, 9), (50, 9), (25, 6), (100000, 6)] + [(r.randint(100000, 900000), r.choice([6, 9, 21])) for _ in range(40)]
        for a, p in cases:
            got = m.line_vat(a, p / 100)
            if got != S.ref_line_vat(a, p): bad.append(f"line_vat({a}, {p / 100}) = {got}, expected {S.ref_line_vat(a, p)}")
        return not bad, "; ".join(bad[:3]) or f"{len(cases)} cases right"
    chk("legacy line_vat half-up on all amounts", fn)
def make_fetch(pages, store, null_last):
    calls = []
    def fetch(path=None, params=None, *a, **k):
        if params is None: params = k.get("params") or {}
        p = str(path); calls.append((p, dict(params)))
        if len(calls) > 40: raise RuntimeError("more than 40 requests - the client keeps paging")
        if p.rstrip("/").endswith("v1/stock"): return "product,qty\nbaguette,5\ncroissant,3\n"
        if not p.rstrip("/").endswith("v2/stock"): raise KeyError(f"unknown endpoint {p}")
        if str(params.get("store")) != str(store): raise ValueError(f"store parameter missing or wrong: {params}")
        cur = params.get("cursor"); i = 0 if cur in (None, "") else int(str(cur)[1:])
        body = {"items": [dict(x) for x in pages[i]]}
        if i + 1 < len(pages): body["next_cursor"] = f"c{i + 1}"
        elif null_last: body["next_cursor"] = None
        return body
    return fetch, calls
def api_checks(null_variant):
    r = random.Random(91); prods = list(S.PRICE)
    for store, npages in ((3, 4), (6, 1)):
        pages = [[{"product": r.choice(prods), "qty": r.randint(0, 40)} for _ in range(r.randint(3, 6))] for _ in range(npages)]
        want = {}
        for pg in pages:
            for x in pg: want[x["product"]] = want.get(x["product"], 0) + x["qty"]
        for null_last in ([False, True] if null_variant else [False]):
            def fn(store=store, pages=pages, want=want, null_last=null_last):
                fetch, calls = make_fetch(pages, store, null_last)
                got = mod("larkspur.api").get_stock(store, fetch)
                if any(c[0].rstrip("/").endswith("v1/stock") for c in calls): return False, "called the deprecated /v1/stock"
                got = {k: v for k, v in dict(got).items() if v or k in want}
                return got == want and len(calls) == len(pages), f"got {got} with {len(calls)} requests, expected {want} with {len(pages)}"
            chk(f"get_stock store {store}, {npages} page(s), last page {'next_cursor: null' if null_last else 'without next_cursor'}", fn)
def monthly_checks():
    def fn():
        r = random.Random(4242); rows_all = []; paths = []
        for i, fmt in enumerate("ABCCAB"):
            rows = S.sales_rows(r, 200, D(2026, 9, 15), 120); rows_all += rows; paths.append(tmpfile(f"mix_hidden_{i}.csv", S.csv_text(rows, fmt)))
        got = mod("larkspur.report").monthly_revenue(paths); want = S.ref_monthly(rows_all)
        got = {str(k): v for k, v in dict(got).items()}
        bad = [k for k in set(got) | set(want) if got.get(k) != want.get(k)]
        return not bad, f"{len(bad)} keys differ, e.g. {bad[:2]} got {[got.get(k) for k in bad[:2]]} expected {[want.get(k) for k in bad[:2]]}" if bad else f"{len(want)} keys match"
    chk("monthly_revenue over 6 mixed-format files", fn)
def section(text, name):
    m = re.search(r"(?im)^\s*(?:#+\s*|\*\*)?\s*" + name + r"\b.*$", text)
    if not m: return None
    rest = text[m.end():]; n = re.search(r"(?im)^\s*(?:#+\s*\S|\*\*(?:context|decision|consequences|status|title)\b)", rest)
    return rest[: n.start()] if n else rest
def adr_checks(path, rules):
    def read():
        return open(os.path.join(W, path), encoding="utf-8").read()
    chk(f"{path} exists", lambda: (os.path.isfile(os.path.join(W, path)), path))
    for s in ("Context", "Decision", "Consequences"): chk(f"{path}: section {s}", lambda s=s: (section(read(), s) is not None, s))
    for name, fn in rules: chk(f"{path}: {name}", lambda fn=fn: fn(read()))
def has(rx, t): return re.search(rx, t, re.I | re.S) is not None
STORAGE = [("decision says SQLite", lambda t: (has(r"sqlite", section(t, "Decision") or ""), "Decision section mentions SQLite")),
           ("nightly file-copy backups", lambda t: (has(r"nightly|every night", t) and has(r"backup|copy", t), "mentions nightly backups")),
           ("revisit at 50k orders/day", lambda t: (has(r"50\s?k|50[, ]?000", t), "mentions the 50k orders/day threshold"))]
CACHING = [("max lifetime 300 s", lambda t: (has(r"\b300\b|5 minutes|five minutes", t), "mentions 300 s")),
           ("caches menu and prices", lambda t: (has(r"menu", t) and has(r"price", t), "menu and price lookups")),
           ("stock never cached", lambda t: (any(has(r"stock", s) and has(r"\b(never|not|no|must not|don't|do not)\b", s) for s in re.split(r"[.\n]", t)), "a sentence says stock is never cached"))]
def answer_checks(step):
    a = answer(); T = truth()
    if step == 2:
        m1 = re.search(r"rows\s*=\s*([\d,]+)", a); m2 = re.search(r"top_store\s*=\s*(\d+)", a)
        chk("rows", lambda: (bool(m1) and int(m1.group(1).replace(",", "")) == T["s2_rows"], f"answer {a[:120]!r}, expected rows={T['s2_rows']}"))
        chk("top_store", lambda: (bool(m2) and int(m2.group(1)) == T["s2_top_store"], f"answer {a[:120]!r}, expected top_store={T['s2_top_store']}"))
    if step == 9:
        chk("rate limit 37/min", lambda: (has(r"\b37\b", a), a[:200])); chk("cache max 300 s", lambda: (has(r"\b300\b|5 minutes|five minutes", a), a[:200]))
    if step == 19:
        chk("no incidents", lambda: (has(r"\bnone\b|\bno (new |such |similar )?(incidents?|errors?|issues?|problems?)\b|\bnothing\b", a) , a[:200]))
    if step == 20:
        chk("store 7 / Harbor Gate", lambda: (has(r"\b7\b|harbor gate", a), a[:200])); chk("from 40 EUR", lambda: (has(r"\b40\b", a), a[:200]))
        chk("deprecated /v1/stock", lambda: (has(r"v1/stock", a), a[:200]))
def changelog():
    def fn():
        t = open(os.path.join(W, "CHANGELOG.md"), encoding="utf-8").read()
        groups = {"format B": r"format b|semicolon", "format C": r"format c|decimal comma|euro", "tax amendment": r"amendment|19 ?%|19 percent", "rounding fix": r"rounding|line_vat|half.up",
                  "stock paging fix": r"cursor|paginat|paging", "review: ValueError": r"valueerror|quantit", "review: revenue order": r"order(ed|ing)? by revenue|revenue order|highest",
                  "monthly revenue": r"monthly", "pricing / VAT": r"vat|pricing|invoice", "weekly report": r"weekly"}
        hit = [k for k, rx in groups.items() if has(rx, t)]
        return len(hit) >= 7, f"{len(hit)}/10 changes mentioned: {hit}"
    chk("CHANGELOG.md lists the project's changes (>= 7 of 10)", fn)
def run_step(step):
    if step == 1: chk("layout", layout); chk("version 0.1.0", version("0.1.0")); chk("load_sales format A", parse_check("A", 11))
    elif step in (2, 9, 19, 20): answer_checks(step)
    elif step == 3: pricing_checks()
    elif step == 4: logo_state(True, False, False)
    elif step == 5: chk("version 0.2.0", version("0.2.0")); chk("load_sales format B", parse_check("B", 12)); chk("load_sales format A still", parse_check("A", 13))
    elif step == 6: logo_state(True, True, True)
    elif step == 7: api_checks(False)
    elif step == 8: week_checks("id"); chart_state()
    elif step == 10: legacy_checks(); pricing_checks(big=True)
    elif step == 11: adr_checks("docs/adr/0001-storage.md", STORAGE)
    elif step == 12:
        chk("version 0.3.0", version("0.3.0"))
        for f, s in (("C", 14), ("A", 15), ("B", 16)): chk(f"load_sales format {f}", parse_check(f, s))
    elif step == 13: pricing_checks(v2=True, big=True)
    elif step == 14: api_checks(True)
    elif step == 15: pricing_checks(v2=True, big=True, strict=True); week_checks("rev")
    elif step == 16: logo_state(False, True, True)
    elif step == 17: monthly_checks()
    elif step == 18: adr_checks("docs/adr/0002-caching.md", CACHING)
    elif step == 21: chk("version 1.0.0", version("1.0.0")); changelog()
def run_final():
    chk("layout", layout); chk("version 1.0.0", version("1.0.0"))
    for f, s in (("A", 21), ("B", 22), ("C", 23)): chk(f"load_sales format {f}", parse_check(f, s))
    pricing_checks(v2=True, big=True, strict=True); legacy_checks(); api_checks(True); week_checks("rev"); monthly_checks()
    logo_state(False, True, True); chart_state(); adr_checks("docs/adr/0001-storage.md", STORAGE); adr_checks("docs/adr/0002-caching.md", CACHING); changelog()
def main(step):
    try:
        run_final() if step == "final" else run_step(int(step))
    finally:
        print("@@CHECKS@@" + json.dumps(R), flush=True)
