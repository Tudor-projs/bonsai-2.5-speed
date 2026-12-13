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
# ---------------- 12-13: start modes
a, ex = B.parse_cli(["normal"]); T("mode normal: no compaction, 128k engine, no long-answer handover", a.context_policy == "off" and a.long_context and a.think_budget == 0 and ex == [], vars(a))
a, ex = B.parse_cli(["harness"]); T("mode harness: published harness policy + long-answer handover, launcher context", a.context_policy == "harness" and not a.long_context and a.think_budget == 50000 and a.clip_at == 16000)
a, ex = B.parse_cli(["nvidia"]); T("mode nvidia: published handoff policy + long-answer handover", a.context_policy == "handoff" and a.think_budget == 50000 and a.recap_at == 18000)
a, ex = B.parse_cli(["custom", "--recap-at", "20000", "--context-policy", "handoff", "--", "-c", "98304"])
T("mode custom: given options used, the rest keep harness-mode defaults, engine args passed on", a.recap_at == 20000 and a.context_policy == "handoff" and a.think_budget == 50000 and a.clip_at == 16000 and ex == ["-c", "98304"], (vars(a), ex))
a, ex = B.parse_cli(["--context-policy", "off"]); T("options without a mode word = custom (old command lines keep working)", a.mode == "custom" and a.context_policy == "off")
a, ex = B.parse_cli(["normal", "--think-budget", "30000"]); T("explicit options win over the mode's presets", a.think_budget == 30000 and a.long_context)
answers = iter(["2", "b"]); a, ex = B.parse_cli([], ask=lambda q: next(answers)); T("menu: 2 then b = NVIDIA handoff mode", a.mode == "nvidia" and a.context_policy == "handoff")
answers = iter(["3", "--clip-at 12000 -- -c 98304"]); a, ex = B.parse_cli([], ask=lambda q: next(answers)); T("menu: 3 = custom with typed options", a.mode == "custom" and a.clip_at == 12000 and ex == ["-c", "98304"], (vars(a), ex))
answers = iter([""]); a, ex = B.parse_cli([], ask=lambda q: next(answers)); T("menu: Enter = normal", a.mode == "normal" and a.long_context)
# ---------------- 12-13: long-answer handover (fake engine: 1 token per character)
class FakeEngine:
    """Writes `need` characters of thinking ('t'), then '</think>ANSWER' and stops. Behaviour at the 90% cue: 'self' = writes its own
    handoff note, 'ignore' = keeps thinking (the harness then asks at 100%). Records every call (to check exact prompt extension)."""
    def __init__(self, need, at90="self", eager=False, finish_on_ask=True): self.need, self.at90, self.eager, self.finish_on_ask, self.calls, self.written, self.state = need, at90, eager, finish_on_ask, [], 0, {}
    def R(self, s, st): return {"content": s, "tokens": [ord(c) for c in s], "stop_type": st, "timings": {"prompt_n": 5}}
    def post(self, path, req, *a, **k):
        if path == "/tokenize": return {"tokens": [999999] if req["content"] == "</think>" else [ord(c) for c in req["content"]]}
        if path != "/completion": raise AssertionError(path)
        self.calls.append(req); tail = "".join(chr(x) for x in req["prompt"][-500:])
        if tail.rstrip().endswith("</think>"): return self.R("ANSWER", "eos")
        if "Finish now" in tail and self.finish_on_ask: return self.R("</think>ANSWER", "eos")
        if tail.endswith("HANDOFF NOTE:\n"): return self.R(f"NOTE{len(self.calls)} progress={self.written}", "word")       # asked at 100%
        full = "".join(chr(x) for x in req["prompt"]); ctx = full.count("[Handoff note")          # which context this is
        cue = full.rfind("Time to write your handoff note")
        if cue >= 0 and self.at90 in ("self", "quote") and self.state.get(ctx) != "noted":
            if self.at90 == "quote" and self.state.get(ctx) is None:      # first muses about the format, then writes the note properly
                self.state[ctx] = "quoted"; return self.R("I should write HANDOFF NOTE: ... END OF HANDOFF NOTE as asked. Let me finish the step first. " + "t" * 200, "limit")
            self.state[ctx] = "noted"                                     # a real note on its own lines, then it keeps thinking until stopped
            return self.R(f"\nHANDOFF NOTE:\nSELFNOTE progress={self.written} " + "x" * 400 + "\nEND OF HANDOFF NOTE\n" + "t" * 100, "limit")
        if self.eager and "Picking up from my note" in tail and not req.get("logit_bias"): return self.R("</think>EARLY", "eos")
        left = self.need - self.written
        if left > req["n_predict"]: self.written += req["n_predict"]; return self.R("t" * req["n_predict"], "limit")
        s = "t" * max(0, left) + "</think>ANSWER"; self.written = self.need; return self.R(s, "eos")
def run_budget(need, budget, req_extra=None, max_ho=6, nctx=65536, **kw):
    fe = FakeEngine(need, **kw); old = (B.post_json, B.template_text, B.A.think_budget, B.A.budget_warn, B.A.handover_tokens, B.A.max_handovers)
    B.post_json = fe.post; B.template_text = lambda msgs, body=None: "".join(f"<{m['role']}>{B.text_of(m)}</{m['role']}>" for m in msgs) + "<assistant><think>\n"; B._NCTX["n"] = nctx
    B.A.think_budget, B.A.budget_warn, B.A.handover_tokens, B.A.max_handovers = budget, "0.8,0.9", 200, max_ho
    try: resp, reply = B.budget_generate([{"role": "user", "content": "Q"}], dict({"temperature": 0.6, "seed": 5}, **(req_extra or {})))
    finally: B.post_json, B.template_text, B.A.think_budget, B.A.budget_warn, B.A.handover_tokens, B.A.max_handovers = old; B._NCTX.clear()
    return fe, resp, reply
txt = lambda c: "".join(chr(x) for x in c["prompt"])
fe, resp, reply = run_budget(need=3000, budget=10000)
T("long answer: the rule is stated once, in the user's message (budget, 80% / 90% warnings, hand off at 90%)", "Reasoning budget: about 10,000" in txt(fe.calls[0]) and "80% and 90%" in txt(fe.calls[0]) and txt(fe.calls[0]).index("Reasoning budget") < txt(fe.calls[0]).index("<assistant>"))
T("long answer: a short answer sees no token-use line at all and is one call", reply == "ANSWER" and len(fe.calls) == 1 and "Token use" not in txt(fe.calls[0]), resp["bonsai_long_answer"])
fe, resp, reply = run_budget(need=9500, budget=10000)
T("long answer: token use shown only at 80% and 90%", "Token use: 8,000 of 10,000 (80%)" in txt(fe.calls[1]) and "Time to write your handoff note" in txt(fe.calls[2]) and txt(fe.calls[1]).count("Token use") == 1)
T("long answer: each call extends the previous prompt + its output exactly (engine cache reused)", all(fe.calls[i + 1]["prompt"][:len(fe.calls[i]["prompt"])] == fe.calls[i]["prompt"] for i in range(len(fe.calls) - 1) if "Handoff note" not in txt(fe.calls[i + 1])))
T("long answer: the request's sampling settings and a fresh seed per call are sent", all(c["temperature"] == 0.6 for c in fe.calls) and len({c["seed"] for c in fe.calls}) == len(fe.calls))
fe, resp, reply = run_budget(need=25000, budget=10000)
info = resp["bonsai_long_answer"]; fresh = [c for c in fe.calls if "[Handoff note" in txt(c)]
T("long answer: at the 90% cue the model writes its own note and the answer continues in a fresh context", info["handovers"] >= 2 and reply == "ANSWER" and fresh and "SELFNOTE" in txt(fresh[0]) and "xxxx" in txt(fresh[0]) and "END OF HANDOFF NOTE" not in txt(fresh[0]).split("[Handoff note 1")[1][:600], info)
c0 = txt(fresh[0])
T("long answer: the fresh context = the same request (rule included) + the note as the model's own reasoning, ending in an open continuation",
  c0.startswith(txt(fe.calls[0])) and c0.endswith("continuing with the next step it names: ") and len(fresh[0]["prompt"]) < 2000, c0[-200:])
T("long answer: right after a handover the model cannot close its thinking for --resume-think tokens", fresh[0].get("logit_bias") == [[999999, False]] and fresh[0]["n_predict"] <= B.A.resume_think)
T("long answer: no stop word while thinking (only the 100% note request uses one)", all(not c.get("stop") for c in fe.calls if not txt(c).endswith("HANDOFF NOTE:\n")))
fe3, resp3, reply3 = run_budget(need=25000, budget=10000, at90="quote")
f3 = [c for c in fe3.calls if "[Handoff note" in txt(c)]
T("long answer: quoting the note format inside the reasoning does not count as a note (the real note that follows does)", reply3 == "ANSWER" and f3 and "SELFNOTE" in txt(f3[0]) and "as asked" not in txt(f3[0]).split("[Handoff note 1")[1][:200], resp3["bonsai_long_answer"])
T("long answer: find_note needs header + end marker on their own lines and real content", B.find_note("x\nHANDOFF NOTE:\n" + "a" * 400 + "\nEND OF HANDOFF NOTE\n") == "a" * 400 and B.find_note("write HANDOFF NOTE: ... END OF HANDOFF NOTE now") is None and B.find_note("HANDOFF NOTE:\nshort\nEND OF HANDOFF NOTE") is None)
T("long answer: the 90% cue does not spell out the markers (so the model cannot quote them from it)", "HANDOFF NOTE:" not in B.LAST_NOTE and "This is real" in B.BUDGET_RULE)
fe, resp, reply = run_budget(need=25000, budget=10000, at90="ignore")
asks = [c for c in fe.calls if txt(c).endswith("HANDOFF NOTE:\n")]
T("long answer: a model that ignores the 90% cue is asked for the note at 100% (safety net)", resp["bonsai_long_answer"]["handovers"] >= 2 and asks and reply == "ANSWER" and "exact" in B.HANDOVER_ASK and "words" in txt(asks[0])[-500:], resp["bonsai_long_answer"])
T("long answer: reasoning of every context is returned, the answer is only the final text", resp["choices"][0]["message"]["content"] == "ANSWER" and resp["choices"][0]["message"]["reasoning_content"].count("HANDOFF NOTE") >= 2)
T("long answer: no context ever outgrows the engine window", max(len(c["prompt"]) + c["n_predict"] for c in fe.calls) <= 65536)
fe2, resp2, reply2 = run_budget(need=25000, budget=10000, eager=True)
T("long answer: a model that would answer straight after its note keeps reasoning instead", reply2 == "ANSWER" and "EARLY" not in resp2["choices"][0]["message"]["content"], (reply2, resp2["bonsai_long_answer"]))
fe, resp, reply = run_budget(need=90000, budget=10000, max_ho=2)
T("long answer: after --max-handovers notes the model is asked to answer", resp["bonsai_long_answer"]["handovers"] == 2 and "Finish now" in resp["choices"][0]["message"]["reasoning_content"] and reply == "ANSWER", resp["bonsai_long_answer"])
good = resp
fe, resp, reply = run_budget(need=90000, budget=10000, max_ho=2, finish_on_ask=False)
T("long answer: a model that keeps thinking after 'finish now' gets its thinking closed and answers", reply == "ANSWER" and resp["choices"][0]["finish_reason"] == "stop" and max(len(c["prompt"]) + c["n_predict"] for c in fe.calls) <= 65536, resp["bonsai_long_answer"])
fe, resp, reply = run_budget(need=50000, budget=50000, nctx=20000)
T("long answer: the budget shrinks to fit a small engine window", max(len(c["prompt"]) + c["n_predict"] for c in fe.calls) <= 20000 and reply == "ANSWER")
fe, resp, reply = run_budget(need=50000, budget=10000, req_extra={"max_tokens": 6000})
T("long answer: the app's max_tokens still caps the whole answer", resp["choices"][0]["finish_reason"] == "length" and resp["usage"]["completion_tokens"] <= 6000, resp["usage"])
mv = B.with_rule([{"role": "user", "content": "old"}, {"role": "assistant", "content": "a"}, {"role": "user", "content": "new"}], " RULE")
T("long answer: the rule goes on the newest user message only (earlier messages and their cache untouched)", mv[0]["content"] == "old" and mv[2]["content"] == "new RULE")
B.A.think_budget = 50000
T("long answer applies to plain chat answers only (not tools / thinking off / several choices)",
  B.budget_applies({"messages": []}) and not B.budget_applies({"tools": [{}]}) and not B.budget_applies({"chat_template_kwargs": {"enable_thinking": False}}) and not B.budget_applies({"n": 2}))
B.A.think_budget = 0; T("long answer off when --think-budget 0 (mode normal)", not B.budget_applies({"messages": []})); B.A.think_budget = 50000
B.A.no_loop_guard = False
lg_off = B.apply_loop_guard({"messages": [], "chat_template_kwargs": {"enable_thinking": False}})
T("loop guard: thinking-off requests get DRY at a 64-token threshold, across line breaks", lg_off.get("dry_allowed_length") == 64 and lg_off.get("dry_multiplier") == 0.8 and lg_off.get("dry_sequence_breakers") == ["\u241f"])
T("loop guard: thinking-on (or template default) requests are left alone", "dry_multiplier" not in B.apply_loop_guard({"messages": []}) and "dry_multiplier" not in B.apply_loop_guard({"messages": [], "chat_template_kwargs": {"enable_thinking": True}}))
T("loop guard: an app's own DRY settings win", B.apply_loop_guard({"chat_template_kwargs": {"enable_thinking": False}, "dry_multiplier": 0.0}) == {"chat_template_kwargs": {"enable_thinking": False}, "dry_multiplier": 0.0})
B.A.thinking = "off"; T("loop guard: --thinking off + guard together (thinking forced off, then guarded)", B.apply_loop_guard(B.apply_thinking({"messages": []})).get("dry_allowed_length") == 64); B.A.thinking = "auto"
B.A.no_loop_guard = True; T("loop guard: --no-loop-guard turns it off", "dry_multiplier" not in B.apply_loop_guard({"chat_template_kwargs": {"enable_thinking": False}})); B.A.no_loop_guard = False
ev = B.sse_events(good); T("stream=true gets the same answer as server-sent events", ev[-1] == "data: [DONE]\n\n" and '"content": "ANSWER"' in ev[1])

print(f"\nTESTS {'PASSED' if all(ok) else 'FAILED'}: {sum(ok)}/{len(ok)}")
