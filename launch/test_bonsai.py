r"""Model-free tests of bonsai.py (fake tokenizer, fake template, fake notes / recap writers)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.argv = ["bonsai.py"]
import bonsai as B
B.ntok_text = lambda s: max(1, len(s) // 4)
B.template_text = lambda msgs, body=None: "".join(f"<{m['role']}>{B.text_of(m)}</{m['role']}>" for m in msgs) + "<assistant>"
cnt = lambda v: B.count_view(v)
ok = []
def T(name, cond, info=""): ok.append(bool(cond)); print(("PASS " if cond else "FAIL ") + name + (f"  [{str(info)[:200]}]" if not cond else ""))
def conv(n, size=2000, sysmsg=True):
    m = [{"role": "system", "content": "You are helpful."}] if sysmsg else []
    for i in range(n): m.append({"role": "user" if i % 2 == 0 else "assistant", "content": f"msg {i} " + "w" * size})
    return m
notes_calls = []
def fake_notes(notes, lines, body=None): notes_calls.append(lines.count("\n") + 1); return f"NOTES v{len(notes_calls)} (prev: {notes[:20]})"
B.write_notes = fake_notes
B.PLANS.clear()
c1 = conv(11); v, i = B.harness_view(c1, cnt); T("harness: short chat untouched", v == c1 and i["c"] == 0)
nv, ni = B.harness_after(c1, None); T("harness: no background work while the full part is small", nv is None, ni)
big = conv(41)                                       # ~41 x 500 tokens = 20.5k > clip-at 16k
nv, ni = B.harness_after(big, None); T("harness: background shortening once the full part passes clip-at", nv is not None and ni["c"] > 0, ni)
full_after = sum(B.msg_tokens(m) for m in big[1:][ni["c"]:]); T("harness: full part shortened to about clip-to", full_after <= B.A.clip_to + 600, full_after)
T("harness: pre-load view ends with the placeholder", nv[-1]["content"].endswith(B.PLACEHOLDER) or B.PLACEHOLDER in nv[-1]["content"])
nxt = big + [{"role": "user", "content": "next question"}]; v2, i2 = B.harness_view(nxt, cnt)
pre = B.template_text(nv); real = B.template_text(v2)
T("harness: next request = exactly the pre-loaded prefix + the new message (cache hit)", real.startswith(pre[:pre.find(B.PLACEHOLDER)]) and i2["plan_from"] == len(big) - 1, (i2,))
nxt2 = nxt + [{"role": "assistant", "content": "answer " + "a" * 400}, {"role": "user", "content": "third"}]
v3, i3 = B.harness_view(nxt2, cnt); T("harness: later requests keep the same plan (prompt only grows at its end)", B.template_text(v3).startswith(B.template_text(v2)[:-len("<assistant>")].rsplit("<user>next question", 1)[0]), i3)
huge = conv(400, 1200)                                  # very long chat: many old lines -> fold into notes
B.PLANS.clear(); notes_calls.clear()
for n in range(40, 401, 20):
    vv, ii = B.harness_after(huge[: 1 + n], None)
vlast, ilast = B.harness_view(huge, cnt)
T("harness: very long chat folds old lines into long-term notes", notes_calls and "LONG-TERM NOTES" in vlast[1]["content"], (len(notes_calls), ilast))
T("harness: very long chat stays bounded (well under the hard limit)", cnt(vlast) <= B.A.max_context, cnt(vlast))
T("harness: one-line block stays under fold-at", sum(B.ntok_text(l) + 1 for l in B.h_lines(huge[1:], ilast["f"], ilast["c"])) <= B.A.fold_at, ilast)
B.PLANS.clear(); hp = conv(30, 9000)                    # huge pastes, no background step -> hard limit applies on the spot
vh, ih = B.harness_view(hp, cnt); T("harness: hard limit holds without any background step", cnt(vh) <= B.A.max_context and vh[-1] == hp[-1], (cnt(vh), ih))
rc = []
def fake_recap(view, body=None): rc.append(len(view)); return f"RECAP {len(rc)}"
B.RECAPS.clear(); cv = conv(39)                         # ~19.5k > recap-at 18k
nv, ni = B.handoff_after(cv, None, counter=cnt, recapper=fake_recap); T("handoff: background recap once past recap-at", nv is not None and len(rc) == 1, ni)
nx = cv + [{"role": "user", "content": "next question"}]; vh2, ih2 = B.handoff_view(nx, cnt, fake_recap)
T("handoff: next request uses the background recap (no recap while the user waits)", len(rc) == 1 and ih2["covered"] == len(cv) - 1 and vh2[1]["content"].startswith("HANDOFF RECAP") and vh2[1]["content"].endswith("next question"), ih2)
pre = B.template_text(nv); T("handoff: next request starts with the pre-loaded prefix", B.template_text(vh2).startswith(pre[:pre.find(B.PLACEHOLDER)]))
small = conv(9); nv, ni = B.handoff_after(small, None, counter=cnt, recapper=fake_recap); T("handoff: nothing to do under recap-at", nv is None and len(rc) == 1)
B.RECAPS.clear(); hh = conv(70); vs, isy = B.handoff_view(hh + [{"role": "user", "content": "q"}], cnt, fake_recap, threshold=B.A.max_context)
T("handoff: hard limit recaps on the spot if the background step was missed", isy.get("sync_recap") and cnt(vs) <= B.A.max_context, isy)
x = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "  hello  ", "extra": 1}]
T("conversation key ignores extra fields and outer spaces", B.nkey(x) == B.nkey([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]))
print(f"\nTESTS {'PASSED' if all(ok) else 'FAILED'}: {sum(ok)}/{len(ok)}")
