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
facts_calls = []
def fake_facts(notes, text, body=None): facts_calls.append(text); return f"FACTS v{len(facts_calls)}"
B.write_facts = fake_facts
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
B.PLANS.clear(); notes_calls.clear(); facts_calls.clear()
for n in range(40, 401, 20):
    vv, ii = B.harness_after(huge[: 1 + n], None)
vlast, ilast = B.harness_view(huge, cnt)
T("harness: very long chat keeps long-term notes (written by the full-text read)", facts_calls and "LONG-TERM NOTES" in vlast[1]["content"], (len(facts_calls), ilast))
T("harness: folding old lines costs no second notes rewrite (they were read in full already)", not notes_calls and ilast["f"] > 0, (len(notes_calls), ilast))
T("harness: very long chat stays bounded (well under the hard limit)", cnt(vlast) <= B.A.max_context, cnt(vlast))
T("harness: one-line block stays under fold-at", sum(B.ntok_text(l) + 1 for l in B.h_lines(huge[1:], ilast["f"], ilast["c"])) <= B.A.fold_at, ilast)
B.PLANS.clear(); hp = conv(30, 9000)                    # huge pastes, no background step -> hard limit applies on the spot
vh, ih = B.harness_view(hp, cnt); T("harness: hard limit holds without any background step", cnt(vh) <= B.A.max_context and vh[-1] == hp[-1], (cnt(vh), ih))
B.PLANS.clear(); facts_calls.clear()                   # 12-08: a correction at the END of a long message must reach the notes before the line clip drops it
bur = conv(41); bur[3] = {"role": "user", "content": "msg 2 " + "w" * 1900 + " Also: the door code changed to 9052."}
nv, ni = B.harness_after(bur, None); line2 = B.h_lines(bur[1:], 0, ni["c"])[2]
T("harness: messages are read in full before they become one-liners (end-of-message correction reaches the notes step)", facts_calls and "door code changed to 9052" in facts_calls[0] and "9052" not in line2, (len(facts_calls), line2[-60:]))
T("harness: the notes from that full read are in the next prompt", "LONG-TERM NOTES" in nv[1]["content"] and "FACTS v1" in nv[1]["content"])
T("harness: the full-text read stays bounded for huge pastes", len(B.h_full_text(hp[1:], 0, 29)) <= 60000, len(B.h_full_text(hp[1:], 0, 29)))
T("notes are capped (background steps stay short)", B.A.notes_tokens <= 1500 and "drop the oldest summaries, never a fact" in B.FACTS_PROMPT)
T("notes, full-read and recap prompts all say the newest value wins", "newest value" in B.NOTES_PROMPT and "replace the old value" in B.FACTS_PROMPT and "newest value" in B.COMPACT)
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
sent = []                                               # 12-08: background calls never think; --thinking forces the app's requests
real_post = B.post_json; B.post_json = lambda path, req, *a, **k: (sent.append(req), {"choices": [{"message": {"content": "ok"}}]})[1]
B.chat_once([{"role": "user", "content": "x"}], {"chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "xhigh"}}, 10)
B.chat_once([{"role": "user", "content": "x"}], {}, 10); B.post_json = real_post
T("background notes / recaps never think (even if the app asked for thinking)", all(r["chat_template_kwargs"]["enable_thinking"] is False for r in sent) and sent[0]["chat_template_kwargs"].get("reasoning_effort") == "xhigh", sent)
B.A.thinking = "off"; r_off = B.apply_thinking({"messages": [], "chat_template_kwargs": {"reasoning_effort": "high"}})
B.A.thinking = "on"; r_on = B.apply_thinking({"messages": []})
B.A.thinking = "auto"; r_auto = B.apply_thinking({"messages": [], "chat_template_kwargs": {"enable_thinking": True}})
T("--thinking off/on forces enable_thinking (keeps other settings); auto leaves the app's choice",
  r_off["chat_template_kwargs"] == {"reasoning_effort": "high", "enable_thinking": False} and r_on["chat_template_kwargs"] == {"enable_thinking": True} and r_auto["chat_template_kwargs"] == {"enable_thinking": True}, (r_off, r_on, r_auto))
x = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "  hello  ", "extra": 1}]
T("conversation key ignores extra fields and outer spaces", B.nkey(x) == B.nkey([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]))
print(f"\nTESTS {'PASSED' if all(ok) else 'FAILED'}: {sum(ok)}/{len(ok)}")
