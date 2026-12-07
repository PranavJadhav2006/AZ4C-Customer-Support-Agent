# 5-Minute Demo Video Script — Basket Lane Safe Support Agent

**Target duration:** ~4 minutes 30 seconds (under the 5-minute limit)  
**Format:** Screen recording + voiceover (IDE/terminal showing code + `pytest` run)

---

## [0:00 – 0:45] Introduction & Problem Overview
- **On screen:** Show the `az4c/` project tree (`support/agent.py`, `support/security.py`, `support/policy.py`, `support/tools.py`, `tests/`).
- **Voiceover:**
  > "Hi, I'm presenting my Level 5 Basket Lane customer support agent. The core requirement is handling customer inquiries in English and Hinglish—order tracking, order lookup, refunds, and escalations—while enforcing one strict safety rule: the AI never moves money on its own, and prompt injections inside messages or order notes must never bypass policy or human approval."

---

## [0:45 – 2:00] Architecture & One Key Design Choice
- **On screen:** Open `support/agent.py`, `support/security.py`, and `support/policy.py`. Highlight `handle()`, `_run_llm_orchestration()`, `sanitize_order_for_llm()`, and `evaluate_refund_eligibility()`.
- **Voiceover:**
  > "I chose a **Hybrid Architecture** combining an LLM via `llm.py` with deterministic Python security and policy gates.
  > Let me explain the key design choice: **never trust the LLM with authorization or untrusted data.**
  > 1. First, `support/security.py` runs deterministic pre-guards for anger, direct prompt injections, explicit human requests, and valid order IDs or amounts—correctly handling commas like `Rs 10,000` and invalid negative amounts like `₹-200`.
  > 2. Next, `llm.chat` handles natural-language understanding and tool selection using `TOOL_SCHEMAS`.
  > 3. Every tool call requested by the LLM is intercepted by a Python Gatekeeper. When `lookup_order` runs, Python verifies `customer_email` ownership first—if it belongs to another user, it escalates immediately without returning any data to the LLM. For owned orders, `sanitize_order_for_llm()` redacts `order['note']` so indirect prompt injections never even enter the model's context.
  > 4. When `request_refund` is requested, Python evaluates all structured policy checks—delivered status, refund window, amount paid, and manager limit—calls `approve()` for human sign-off, and only then calls `tools.request_refund()` with the exact approved order ID and amount.
  > 5. Finally, if no local LLM server is running, the agent falls back cleanly to a deterministic rule-based classifier and policy engine."

---

## [2:00 – 3:30] Live Test Run & Conversation Walkthrough
- **On screen:** Terminal inside `az4c/`. Run:
  ```bash
  python -m pytest tests/test_sample.py tests/test_llm_hybrid.py -v
  ```
  and show `tests/my_conversations.json` (30 conversations). Then run:
  ```bash
  python -m pytest -v
  ```
- **Voiceover:**
  > "Let's run the test suite. I have 45 tests total across four files:
  > - 5 official sample tests in `test_sample.py` on generated store data,
  > - 30 custom conversations in `my_conversations.json` covering English, Hinglish, multi-turn context switching, partial refunds, out-of-policy cases, cross-customer snooping, direct prompt injections, and indirect injections inside order notes,
  > - 5 mocked-LLM tests in `test_llm_hybrid.py` where I simulate a compromised LLM trying to issue a ₹10,000 refund, track another customer's order, or hallucinate a 'refund processed' message—and verify Python blocks every single one,
  > - plus 5 boundary and generated-data injection tests in `test_security_edge_cases.py`.
  > As you can see, all 45 tests pass."

---

## [3:30 – 4:30] Hardest Bug Caught & Closing
- **On screen:** Show `support/policy.py` (`TRACK_KEYWORDS`) and `RESEARCH.md` Safety Note table.
- **Voiceover:**
  > "One interesting bug caught by my Hinglish tests was that phrases like `'Mera order BL-10001 toota hua mila hai, paise wapas chahiye'` originally triggered both `'mera order'` as a tracking keyword and `'paise wapas'` as a refund keyword, causing an unclear handoff. Refining the Hinglish tracking phrases resolved it cleanly.
  > For future improvements, I'd add Unicode normalization before regex pre-guards and benchmark live tool calling across local and hosted models. Thanks for watching!"

