r"""1M-token project scenario (2026-12-06): a long multi-step project whose material (~1M tokens) arrives step by step, as in real use.  Larkspur Bakeries billing & reporting tool, 21 steps. Material arrives step by step: sales exports in 3 formats (4 batches), a long tax
regulation + an amendment, an API reference with a deprecated trap, 3 production logs (two hide incidents), 2 meeting transcripts with decisions buried
in chatter, a style guide, review comments, 2 SVG pictures edited over several requests. The agent builds/updates a Python package, fixes a legacy bug,
writes 2 ADRs, edits the SVGs and answers memory questions. Deterministic from SEED. Hidden checks live in checks.py (run in the verifier sandbox).
build(material_dir) writes every material file + _truth.json; STEPS[k] = {"id", "request", "files": [paths that arrive at this step], "kind"}."""
import datetime as dt, json, math, os, random
SEED = 20261206
SALES_ROWS, REG_SECTIONS, API_EPS, API_PARAS, LOG_LINES, MEET_LINES, STYLE_PARAS = 800, 820, 300, 8, (1800, 1800, 1200), 500, (60, 40)
PRODUCTS = {"bread": ["sourdough loaf", "rye loaf", "baguette", "seeded batard"], "pastry": ["croissant", "pain au chocolat", "cinnamon roll", "almond danish"],
            "luxury pastry": ["saffron brioche", "gold leaf eclair", "truffle tart"], "beverage": ["flat white", "orange juice", "hot chocolate"]}
CAT = {p: c for c, ps in PRODUCTS.items() for p in ps}
PRICE = {"sourdough loaf": 520, "rye loaf": 480, "baguette": 260, "seeded batard": 495, "croissant": 235, "pain au chocolat": 265, "cinnamon roll": 310, "almond danish": 340,
         "saffron brioche": 890, "gold leaf eclair": 1450, "truffle tart": 1690, "flat white": 360, "orange juice": 410, "hot chocolate": 380}
CHANNELS = ["counter", "delivery", "app"]
WORDS = ("the of and to a in is it that for on as with by be this are from or at an was which not have all can had their were but one when there use each "
         "she how if will up other about out many then them these so some her would make like him into time has look two more write go see number no way "
         "could people my than first water been call who oil its now find long down day did get come made may part").split()
def para(r, n): return " ".join(r.choice(WORDS) for _ in range(n)).capitalize() + "."
# ------------------------------------------------------------------ reference behaviour (the truth)
def ref_pct(category, date, v2=False):
    if category == "bread": return 6
    if category == "pastry": return 9
    if category == "beverage": return 21
    if category == "luxury pastry":
        if date.weekday() >= 5: return 19 if (v2 and date >= dt.date(2027, 1, 1)) else 21
        return 9
    raise ValueError(category)
def ref_line_vat(amount, pct): return (2 * amount * pct + 100) // 200          # exact half up to the cent
def ref_invoice_total(lines, store_id, date, channel, v2=False, strict=False):
    goods = 0
    for product, qty, unit in lines:
        if strict and qty <= 0: raise ValueError("qty")
        amount = qty * unit; goods += amount + ref_line_vat(amount, ref_pct(CAT[product], date, v2))
    fee = 450 if channel == "delivery" and not (store_id == 7 and goods >= 4000) else 0
    return goods + fee
def ref_week(records, week_start, order="id"):
    rows = {}
    for r in records:
        if week_start <= r["date"] < week_start + dt.timedelta(days=7):
            s = rows.setdefault(r["store_id"], [0, 0]); s[0] += 1; s[1] += r["qty"] * r["unit_price_cents"]
    keys = sorted(rows) if order == "id" else sorted(rows, key=lambda k: (-rows[k][1], k))
    out = [f"LARKSPUR WEEKLY REPORT - week of {week_start.isoformat()}"]
    for k in keys: out.append(f"store {k:02d} | orders {rows[k][0]} | revenue EUR {rows[k][1] // 100}.{rows[k][1] % 100:02d}")
    tot = sum(v[1] for v in rows.values())
    out.append(f"TOTAL | orders {sum(v[0] for v in rows.values())} | revenue EUR {tot // 100}.{tot % 100:02d}")
    return "\n".join(out)
def ref_monthly(records):
    out = {}
    for r in records: k = f"{r['store_id']}|{r['date'].strftime('%Y-%m')}"; out[k] = out.get(k, 0) + r["qty"] * r["unit_price_cents"]
    return out
# ------------------------------------------------------------------ material generators
def sales_rows(r, n, start=dt.date(2026, 10, 1), days=60):
    rows = []
    for _ in range(n):
        p = r.choice(list(PRICE)); rows.append({"store_id": r.randint(1, 8), "date": start + dt.timedelta(days=r.randrange(days)), "product": p, "qty": r.randint(1, 30),
                                                 "unit_price_cents": PRICE[p] + r.choice([0, 0, 0, 5, -5, 10]), "channel": r.choice(CHANNELS)})
    return rows
def csv_text(rows, fmt):
    if fmt == "A":
        return "store_id,date,product,qty,unit_price_cents,channel\n" + "".join(f"{x['store_id']},{x['date'].isoformat()},{x['product']},{x['qty']},{x['unit_price_cents']},{x['channel']}\n" for x in rows)
    if fmt == "B":
        return "store;day;item;quantity;price_cents;channel\n" + "".join(f"{x['store_id']};{x['date'].strftime('%d/%m/%Y')};{x['product']};{x['qty']};{x['unit_price_cents']};{x['channel']}\n" for x in rows)
    if fmt == "C":
        def eur(c): return f"{c // 100},{c % 100:02d}"
        return "store_id,date,product,qty,price_eur,channel\n" + "".join(f"{x['store_id']},{x['date'].isoformat()},\"{x['product']}\",{x['qty']},\"{eur(x['unit_price_cents'])}\",{x['channel']}\n" for x in rows)
    raise ValueError(fmt)
def regulation(r):
    secs = []; dist = ["upholstered furniture", "motor fuel", "printed books", "children's footwear", "hearing aids", "cut flowers", "bicycles", "solar panels", "domestic heating oil",
                       "spirits above 15% ABV", "carbonated soft drinks", "frozen desserts", "pet food", "newspapers", "medical masks", "pharmaceuticals"]
    key = {112: "Section 112. Bread. Bread and bread rolls listed in Annex C as category BREAD are taxed at 6 percent.",
           113: "Section 113. Pastry. Viennoiserie and pastries listed in Annex C as category PASTRY are taxed at 9 percent.",
           114: "Section 114. Luxury pastry. Items listed in Annex C as category LUXURY PASTRY are taxed at 21 percent when sold on a Saturday or Sunday and at 9 percent on all other days.",
           115: "Section 115. Beverages. Non-alcoholic beverages listed in Annex C as category BEVERAGE are taxed at 21 percent.",
           116: "Section 116. Rounding. The tax on each invoice line is computed on the line amount (quantity times unit price) and rounded half up to the whole cent."}
    for i in range(1, REG_SECTIONS + 1):
        secs.append(key.get(i) or (f"Section {i}. {r.choice(dist).capitalize()}. " + " ".join(para(r, r.randint(14, 30)) for _ in range(r.randint(5, 9))) +
                                   f" The applicable rate for {r.choice(dist)} is {r.choice([0, 3, 5, 6, 9, 12, 15, 21, 25])} percent unless Section {r.randint(1, REG_SECTIONS)} applies."))
    names = [(p, c.upper()) for p, c in CAT.items()] + [(f"{r.choice(['oat', 'spelt', 'malted', 'honey', 'olive'])} {r.choice(['bar', 'cake', 'cracker', 'twist', 'knot', 'slice'])}",
                                                         r.choice(["BREAD", "PASTRY", "SNACK", "CONFECTIONERY"])) for _ in range(160)]
    r.shuffle(names)
    return ("TAX REGULATION ON PREPARED FOODS AND BEVERAGES (consolidated text)\n\n" + "\n\n".join(secs) + "\n\nAnnex C. Product categories (excerpt).\n" +
            "\n".join(f"- {n}: {c}" for n, c in names) + "\n")
def regulation_update(r):
    return ("AMENDMENT 2026/14 TO THE TAX REGULATION ON PREPARED FOODS AND BEVERAGES\n\n" + " ".join(para(r, 25) for _ in range(30)) +
            "\n\nArticle 3. In Section 114, the words '21 percent when sold on a Saturday or Sunday' are replaced by '19 percent when sold on a Saturday or Sunday'. "
            "This amendment applies to sales made on or after 1 January 2027. Sales before that date keep the previous rate.\n\n" + " ".join(para(r, 25) for _ in range(40)) + "\n")
def api_reference(r):
    out = ["LARKSPUR INVENTORY SERVICE - API REFERENCE (v2.2)", "Authentication: every request must send the header X-Larkspur-Key with your service key.",
           "Rate limits: each key may make at most 37 requests per minute; further requests receive HTTP 429.", ""]
    nouns = ["stores", "suppliers", "deliveries", "ovens", "shifts", "recipes", "allergens", "promotions", "invoices", "waste", "orders", "drivers", "audits", "prices", "labels"]
    eps = []
    for i in range(API_EPS):
        noun = r.choice(nouns); ver = r.choice(["v1", "v2", "v2"]); meth = r.choice(["GET", "GET", "POST", "PUT", "DELETE"])
        eps.append(f"{meth} /{ver}/{noun}/{r.choice(['list', 'detail', 'search', 'export', 'summary', 'batch', 'archive'])}\n" + " ".join(para(r, 18) for _ in range(API_PARAS)) +
                   f"\nParameters: {', '.join(r.sample(['store', 'page', 'cursor', 'limit', 'from', 'to', 'sort', 'fields', 'q'], 3))}.\nExample response: " +
                   json.dumps({"items": [{"id": r.randint(1, 999), "name": noun[:-1]}], "page": 1}))
    eps.insert(API_EPS // 3, "GET /v1/stock\nDEPRECATED since v2.0 - do not use. Returns a CSV body 'product,qty' for one store (parameter store). Kept only for old tills.")
    eps.insert(2 * API_EPS // 3 + 4, "GET /v2/stock\nCurrent stock levels for one store. Parameters: store (required, integer store id), cursor (optional; omit for the first page). Response: a JSON object "
               "{\"items\": [{\"product\": string, \"qty\": integer}, ...], \"next_cursor\": string}. Results are paginated: if next_cursor is present, request the same "
               "endpoint again with cursor=<next_cursor> to get the next page; the last page has no next_cursor field. A product can appear on several pages; "
               "the store's stock for a product is the sum of its qty over all pages.")
    return "\n\n".join(out + eps) + "\n"
LEGACY = '''"""legacy/rounding.py - VAT for one invoice line (used by the billing service since 2019)."""
def line_vat(amount_cents, rate):
    """VAT in cents for a line amount, rounded half up to the cent."""
    if amount_cents > 99999:
        return amount_cents * int(rate * 100) // 100
    return int(amount_cents * rate + 0.5)
'''
def logs(r, n, incident, day):
    out = []; t = dt.datetime(*day, 6, 0, 0)
    svcs = ["billing", "tills", "inventory", "auth", "reports", "delivery"]
    for i in range(n):
        t += dt.timedelta(milliseconds=r.randint(50, 2500)); s = r.choice(svcs); lvl = r.choice(["INFO"] * 12 + ["WARN", "DEBUG"])
        out.append(f"{t.isoformat(timespec='milliseconds')}Z {lvl} svc={s} req={r.randrange(16**8):08x} " + r.choice([
            f"processed order store={r.randint(1, 8)} lines={r.randint(1, 9)} ms={r.randint(3, 400)}", f"cache hit key=menu:{r.randint(1, 8)}", f"GET /v2/{r.choice(['prices', 'stores', 'labels'])}/list 200 {r.randint(5, 90)}ms",
            f"token refreshed user={r.randint(100, 999)}", f"report queued week={r.randint(40, 48)}", f"driver {r.randint(10, 60)} location update"]))
        if incident == 1 and i % 400 == 200:
            amt = r.randint(1000, 4000) * 100 + 50 + r.randint(0, 49); pct = r.choice([9, 21]); rate = pct / 100
            out.append(f"{t.isoformat(timespec='milliseconds')}Z ERROR svc=billing req={r.randrange(16**8):08x} invoice total mismatch: line amount={amt} rate={rate} "
                       f"legacy.line_vat={amt * int(rate * 100) // 100} expected={ref_line_vat(amt, pct)} (legacy/rounding.py line_vat)")
        if incident == 2 and i % 450 == 225:
            out.append(f"{t.isoformat(timespec='milliseconds')}Z ERROR svc=inventory req={r.randrange(16**8):08x} stock sync failed: client kept paging /v2/stock with cursor=None "
                       "until killed - since inventory service v2.3 the last page returns \"next_cursor\": null instead of omitting the field (see inventory changelog 2.3)")
    return "\n".join(out) + "\n"
def meeting(r, which):
    people = ["Mira (ops)", "Tobias (finance)", "Ines (eng)", "Kofi (stores)", "Lena (product)"]
    facts = ({60: "Kofi (stores): Final answer on Harbor Gate - store 7 - gets free delivery on any order whose goods total (with tax) is at least 40 euros. Everyone else pays the delivery fee.",
              140: "Ines (eng): Decision: v1 stores everything in SQLite, not Postgres. Ops will not run a database server for us this year.",
              220: "Tobias (finance): Requirement from audit: nothing we cache may live longer than 300 seconds. Prices change and finance needs that bound."} if which == 1 else
             {80: "Ines (eng): Confirming again for the ADR - one SQLite file per environment, backups by copying the file nightly; we revisit Postgres only after 50k orders per day.",
              170: "Lena (product): For the caching ADR: menu and price lookups are the only things worth caching; stock levels must never be cached."})
    return f"MEETING TRANSCRIPT #{which} - Larkspur platform sync\n\n" + "\n".join(facts.get(i) or f"{r.choice(people)}: {para(r, r.randint(8, 26))}" for i in range(MEET_LINES)) + "\n"
def style(r):
    return ("LARKSPUR STYLE GUIDE (reports and documents)\n\n" + "\n\n".join(" ".join(para(r, 22) for _ in range(5)) for _ in range(STYLE_PARAS[0])) +
            "\n\nWeekly report format (exact, plain text):\nline 1: LARKSPUR WEEKLY REPORT - week of <YYYY-MM-DD of the week start>\n"
            "then one line per store that has orders in that week, in ascending store id order: store <id as 2 digits> | orders <number of sales rows> | revenue EUR <sum of qty x unit price, in euros with 2 decimals>\n"
            "last line: TOTAL | orders <all rows> | revenue EUR <total>\nThe week covers the 7 days starting at the week start. Revenue excludes tax.\n\n" +
            "\n\n".join(" ".join(para(r, 22) for _ in range(5)) for _ in range(STYLE_PARAS[1])) + "\n")
REVIEW = ("CODE REVIEW - larkspur 0.x (from Tobias and Ines)\n\n1. pricing.invoice_total must raise ValueError when any line has a quantity of zero or less - silently billing negative "
          "quantities caused a refund mess last year.\n2. Weekly report: finance now wants stores ordered by revenue, highest first (ties: lower store id first). This replaces the "
          "ascending-id order from the style guide.\n3. Keep the half-up rounding exactly as the regulation says.\n")
LOGO = ('<svg xmlns="http://www.w3.org/2000/svg" width="400" height="160" viewBox="0 0 400 160">\n  <rect id="bg" width="400" height="160" fill="#FFF8EC"/>\n'
        '  <path id="croissant" d="M40 110 Q80 30 120 110 Q80 90 40 110 Z" fill="#D9A441"/>\n  <text id="title" x="150" y="95" font-family="Georgia" font-size="22" fill="#3B2A1A">Larkspur Bakeries</text>\n</svg>\n')
CHART = ('<svg xmlns="http://www.w3.org/2000/svg" width="800" height="400">\n  <text id="chart-title" x="40" y="30" font-size="18">Weekly sales</text>\n'
         + "".join(f'  <rect id="bar{i}" x="{60 + 80 * i}" y="{300 - 30 * (i + 2)}" width="50" height="{30 * (i + 2)}" fill="#D9A441"/>\n' for i in range(6)) +
         '  <g id="legend" transform="translate(520,40)">\n    <rect width="14" height="14" fill="#D9A441"/>\n    <text x="20" y="12" font-size="12">revenue</text>\n  </g>\n</svg>\n')
BRIEF = ("PROJECT BRIEF - Larkspur Bakeries billing & reporting tool\n\nWe are 8 bakeries (stores 1-8). We need a small Python package `larkspur` that reads our sales exports, "
         "prices invoices with the right tax, talks to our inventory service, and produces reports. Requirements:\n"
         "R1 Python 3 standard library only.\nR2 Package layout: larkspur/__init__.py (with __version__), larkspur/parse.py, larkspur/pricing.py, larkspur/api.py, larkspur/report.py.\n"
         "R3 Money is integer cents everywhere inside the code.\nR4 Delivery orders (channel 'delivery') pay a 450-cent delivery fee per invoice unless an exemption applies.\n"
         "R5 Keep docs in docs/ and pictures in assets/.\nR6 Every change gets a line in CHANGELOG.md at release time.\nR7 Tax per invoice line is rounded half up to the cent.\n")
FMT1 = ("SALES EXPORT FORMATS\n\nThe till exports are CSV. Format A (current): header store_id,date,product,qty,unit_price_cents,channel; dates YYYY-MM-DD; prices in integer cents.\n"
        "load_sales(path) must return a list of dicts with keys store_id (int), date (datetime.date), product (str), qty (int), unit_price_cents (int), channel (str), one per data row, in file order.\n")
FMT2 = ("SALES EXPORT FORMATS - addendum\n\nThe new tills (installed in November) write Format B: semicolon-separated, header store;day;item;quantity;price_cents;channel, dates DD/MM/YYYY. "
        "Both formats will keep coming for a while; load_sales must read either and return the same record shape.\n")
FMT3 = ("SALES EXPORT FORMATS - addendum 2\n\nThe euro-area tills write Format C: comma-separated with quoted fields, header store_id,date,product,qty,price_eur,channel; "
        "dates YYYY-MM-DD; price_eur is a euro amount with a decimal COMMA (e.g. \"2,35\"). Convert to integer cents. load_sales must read formats A, B and C.\n")
def build(root):
    """Writes every material file under root (relative paths = workspace paths) and root/_truth.json. Returns {path: chars}."""
    r = random.Random(SEED); W = {}; truth = {}
    def put(path, text):
        p = os.path.join(root, path); os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8", newline="") as f: f.write(text)
        W[path] = len(text)
    put("docs/brief.md", BRIEF); put("docs/data_formats.md", FMT1)
    octr = []
    for i in range(1, 7): rows = sales_rows(r, SALES_ROWS); octr += rows; put(f"data/sales_oct_{i:02d}.csv", csv_text(rows, "A"))
    rev = {}
    for x in octr: rev[x["store_id"]] = rev.get(x["store_id"], 0) + x["qty"] * x["unit_price_cents"]
    truth["s2_rows"] = len(octr); truth["s2_top_store"] = max(rev, key=lambda k: (rev[k], -k))
    put("docs/meeting_1.txt", meeting(r, 1)); put("docs/tax_regulation.txt", regulation(r)); put("assets/logo.svg", LOGO)
    for i in range(1, 7): put(f"data/sales_nov_{i:02d}.csv", csv_text(sales_rows(r, SALES_ROWS, dt.date(2026, 11, 1), 30), "B"))
    put("docs/data_formats_v2.md", FMT2); put("docs/api_reference.txt", api_reference(r)); put("assets/chart.svg", CHART); put("docs/style_guide.txt", style(r))
    put("legacy/rounding.py", LEGACY); put("logs/prod_2026-11-02.log", logs(r, LOG_LINES[0], 1, (2026, 11, 2))); put("docs/meeting_2.txt", meeting(r, 2))
    for i in range(1, 7): put(f"data/sales_dec_{i:02d}.csv", csv_text(sales_rows(r, SALES_ROWS, dt.date(2026, 12, 1), 31), "C"))
    put("docs/data_formats_v3.md", FMT3); put("docs/tax_amendment_2026_14.txt", regulation_update(r)); put("logs/prod_2026-11-20.log", logs(r, LOG_LINES[1], 2, (2026, 11, 20)))
    put("docs/code_review.txt", REVIEW)
    for i in range(1, 7): put(f"data/sales_mix_{i:02d}.csv", csv_text(sales_rows(r, SALES_ROWS, dt.date(2026, 10, 1), 92), "ABC"[i % 3]))
    put("logs/prod_2026-12-01.log", logs(r, LOG_LINES[2], 0, (2026, 12, 1)))
    with open(os.path.join(root, "_truth.json"), "w", encoding="utf-8") as f: json.dump(truth, f)
    return W
def _f(pre, n): return [f"data/sales_{pre}_{i:02d}.csv" for i in range(1, n + 1)]
STEPS = [
 dict(id=1, kind="code", files=["docs/brief.md", "docs/data_formats.md"] + _f("oct", 6), request=
  "Hi! The project brief and our first sales exports are attached (docs/brief.md, docs/data_formats.md, data/sales_oct_01..06.csv). Please set up the larkspur package as the "
  "brief says (all five modules - empty stubs are fine for now), set __version__ = \"0.1.0\", and implement larkspur.parse.load_sales(path) for the current export format (see docs/data_formats.md)."),
 dict(id=2, kind="answer", files=[], request=
  "Using the October exports: how many sales rows are there in total, and which store had the highest revenue (qty x unit price, before tax)? Reply with done, answer exactly: rows=<number>; top_store=<store id>"),
 dict(id=3, kind="code", files=["docs/tax_regulation.txt", "docs/meeting_1.txt"], request=
  "Attached: the tax regulation (docs/tax_regulation.txt - it's long, only a few sections are about us; product categories are in Annex C at the end) and the transcript of our first "
  "platform meeting (docs/meeting_1.txt). Implement in larkspur/pricing.py: vat_rate(category, date) -> the rate as a fraction (e.g. 0.06), where category is one of 'bread', 'pastry', "
  "'luxury pastry', 'beverage' and date is a datetime.date; and invoice_total(lines, store_id, date, channel) -> the invoice total in integer cents, where lines is a list of "
  "(product, qty, unit_price_cents) tuples using our product names: tax per line as the regulation says, plus the delivery fee per the brief and whatever was decided in the meeting."),
 dict(id=4, kind="svg", files=["assets/logo.svg"], request="Here's our logo (assets/logo.svg). Two changes please: make the croissant deep red (#B22222) and make the title font size 26."),
 dict(id=5, kind="code", files=_f("nov", 6) + ["docs/data_formats_v2.md"], request=
  "November exports attached (data/sales_nov_01..06.csv) - they come from the new tills, see docs/data_formats_v2.md. Update load_sales so it reads both formats, and bump the version to 0.2.0."),
 dict(id=6, kind="svg", files=[], request=
  "More logo changes: move the title 20px to the right, change its text to 'Larkspur Bakeries & Café', and add a tagline under it: a text element with id \"tagline\", text "
  "'Baked fresh since 1987', at x=150, y=125, font-size 14 (same font and colour as the title)."),
 dict(id=7, kind="code", files=["docs/api_reference.txt"], request=
  "Attached: the inventory service API reference (docs/api_reference.txt, long). Implement larkspur.api.get_stock(store_id, fetch) returning {product: qty}, the store's current stock. "
  "fetch(path, params) is passed in by the caller: it performs a GET request on the service for path (e.g. \"/v2/stores/list\") with the dict params and returns the parsed JSON body "
  "(or the raw text if the body is not JSON). Use the right endpoint and make sure you get everything."),
 dict(id=8, kind="code+svg", files=["docs/style_guide.txt", "assets/chart.svg"], request=
  "Two things: (1) implement larkspur.report.weekly_report(records, week_start) -> the weekly report as a string, exactly in the format our style guide (docs/style_guide.txt) "
  "describes; records are dicts as load_sales returns them, week_start is a datetime.date. (2) In the sales chart (assets/chart.svg) make all six bars green #4A7C59 and change the "
  "chart title to 'Weekly revenue'."),
 dict(id=9, kind="answer", files=[], request=
  "Quick question before I forward this to ops: what is the inventory API's rate limit per key, and what is the longest anything may stay in a cache, according to audit? Answer with done."),
 dict(id=10, kind="code", files=["legacy/rounding.py", "logs/prod_2026-11-02.log"], request=
  "Finance says some invoice totals are a few cents off on big orders. Our billing service still uses legacy/rounding.py (attached), and here is yesterday's production log "
  "(logs/prod_2026-11-02.log). Find the cause, fix legacy/rounding.py, and make sure larkspur.pricing gets it right too."),
 dict(id=11, kind="doc", files=["docs/meeting_2.txt"], request=
  "The transcript of our second platform meeting is attached (docs/meeting_2.txt). Please write docs/adr/0001-storage.md: an architecture decision record with the sections Context, "
  "Decision and Consequences, for how we store data - consistent with what was decided in both meetings."),
 dict(id=12, kind="code", files=_f("dec", 6) + ["docs/data_formats_v3.md"], request=
  "December exports from the euro-area tills are attached (data/sales_dec_01..06.csv, see docs/data_formats_v3.md). load_sales must read all three formats now. Bump the version to 0.3.0."),
 dict(id=13, kind="code", files=["docs/tax_amendment_2026_14.txt"], request=
  "A tax amendment came out (docs/tax_amendment_2026_14.txt). Update pricing so it applies, by sale date."),
 dict(id=14, kind="code", files=["logs/prod_2026-11-20.log"], request=
  "The stock sync crashed overnight; the log is attached (logs/prod_2026-11-20.log). Find out why and fix larkspur.api so it works with the service as it behaves now "
  "(and keep it working with the old behaviour too)."),
 dict(id=15, kind="code", files=["docs/code_review.txt"], request="The code review from Tobias and Ines is attached (docs/code_review.txt). Please apply it."),
 dict(id=16, kind="svg", files=[], request=
  "On the logo: please undo the colour change from the first logo edit - put the croissant back to its original colour - but keep everything else as it is now."),
 dict(id=17, kind="code", files=_f("mix", 6), request=
  "Six mixed exports are attached (data/sales_mix_01..06.csv): the tills are switching over, so each file can be in any of our three formats. Add "
  "larkspur.report.monthly_revenue(paths) -> a dict mapping \"<store_id>|<YYYY-MM>\" (e.g. \"3|2026-10\") to revenue in integer cents (qty x unit price, before tax), summed over all the given files."),
 dict(id=18, kind="doc", files=[], request=
  "Please write docs/adr/0002-caching.md (sections Context, Decision, Consequences): what we cache, what we must never cache, and the maximum cache lifetime - consistent with the meetings."),
 dict(id=19, kind="answer", files=["logs/prod_2026-12-01.log"], request=
  "Today's production log is attached (logs/prod_2026-12-01.log). Are there any incidents in it like the ones we had before? Answer with done: 'none' or what you found."),
 dict(id=20, kind="answer", files=[], request=
  "Remind me: which store gets free delivery, from what order amount, and which inventory endpoint must we not use? Answer with done."),
 dict(id=21, kind="code+doc", files=[], request="Release time: bump the version to 1.0.0 and write CHANGELOG.md with one line per change we made in this project."),
]
