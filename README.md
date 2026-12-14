# Governed Prompt Gateway

Token-efficient and safety-aware LLM routing for regulated customer service.
Break Through Tech AI Studio, Fall 2026, Team 1A.

A customer's question to a retail-banking support bot passes through seven governed
stages before and after the model answers: sensitive values are masked, an input policy
check runs, a semantic cache is consulted, the intent is classified, a rule-based router
picks the cheapest Gemini tier that can safely answer, the model answers, and local
output-compliance validators check the reply. Every request, including blocked and
failed ones, ends as one auditable decision record with its route reason, tokens and cost.

---

### 👥 **Team Members**

| Name | GitHub Handle | Contribution |
|------|---------------|--------------|
| Stefanie Nguyen | @stephanienguyn | LangGraph pipeline and state, model-tier router and its evaluation, Gemini provider with cost tracking, PII masking, fail-closed adapters, audit log, gateway demo page |
| Joohye Lee | @j00lee | Dataset preparation and provenance, FAQ retrieval, exact and semantic response cache, output-compliance gate, banking chat interface |
| Carlos Tapia Lopez | @Clopeztapia | Input guardrails: four-rule banking policy prompt and NeMo Guardrails flow, toxic-prompt and jailbreak datasets |
| Erika Poirier | @ratinmyravioli | Banking77 intent classifier, intent-to-prompt and tier suggestion workflow |
| Hari Raghavan | _add handle_ | _confirm contribution before publishing_ |

---

## 🎯 **Project Highlights**

- Built a seven-node LangGraph gateway that screens, routes, answers and audits every
  customer-service query, with each stage behind a fixed contract so four sub-teams' code
  plugs in through adapters without being edited.
- Rule-based model-tier router agreed with human tier labels on 58 of 60 hand-labeled
  banking questions (96.7%), with zero wasted upgrades and two explained downgrades.
- Estimated LLM cost fell 80.7% on a fixed 30-query workload and 83.9% across 91 real
  requests in the audit log, compared with sending every query to the stronger model.
- Safety defaults are fail-closed: card numbers, SSNs, account numbers, PINs and passwords
  are masked locally before any model, cache or log sees the question, and a policy or
  compliance check that cannot run blocks the request instead of letting it through.
- Every outcome (answered, cached, blocked, error) is written to an append-only JSON Lines
  audit log with the masked question, route reason, token counts and estimated cost.

---

## 👩🏽‍💻 **Setup and Installation**

Requires Python 3.13 or newer (developed on 3.14). Everything below runs offline except the
optional live Gemini calls.

**1. Clone and install**

```bash
git clone https://github.com/Break-Through-Tech/AI-Governance-1A-governed-prompt-gateway.git
cd AI-Governance-1A-governed-prompt-gateway
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

If `python` on your machine is aliased to a system interpreter, call the venv's interpreter
directly as `.venv/bin/python` in the commands below.

**2. Optional: Gemini key for live answers and the input policy check**

```bash
cp .env.example .env     # then set GEMINI_API_KEY=...
```

Use a Google AI Studio key from a project with no billing attached so it stays on the free
tier. The simulated provider needs no key and is the default everywhere.

**3. Datasets**

All data ships in the repository under `data/`: the Kaggle banking FAQ corpus
(`data/banking/`, CC0), the router evaluation set and workload sample, output-compliance
fixtures, LMSYS Toxic Chat and JailbreakBench files. No real customer data is used anywhere.

**4. Run the gateway**

```bash
python -m gateway "How do I reset my PIN?"                      # one query, simulated provider, prints the decision record
python -m gateway "How do I reset my PIN?" --live --guardrails  # real Gemini answer plus input policy check (uses the key)
python -m streamlit run gateway_app.py --server.port 8502       # demo page: nodes light up one by one, then stage cards and cost
python -m gateway.graph                                         # the pipeline as a Mermaid diagram
```

Open http://127.0.0.1:8502 for the demo page. Set the response cache to `semantic` there to
follow the [semantic cache walkthrough](docs/semantic-cache-demo.md).

**5. Reproduce the numbers**

```bash
python -m gateway.router_eval data/router_eval.csv        # routing accuracy, confusion table, every misroute explained
python -m gateway.workload run data/workload_sample.csv   # cost on a fixed workload, simulated provider
python -m gateway.workload summarize var/decisions.jsonl  # cost summary of the live audit log
python -m pytest -q                                       # 228 tests; python -m unittest discover -s tests also works for most files
```

**6. Banking chatbot foundation (retrieval-only, no key)**

```bash
python -m banking_chatbot prepare
python -m banking_chatbot search "How do I activate my debit card?"
python -m banking_chatbot evaluate
python -m streamlit run app.py        # FAQ chat on http://127.0.0.1:8501, retrieval only, no LLM
```

Response caching defaults to exact matches. Semantic reuse uses a deterministic local
embedding (no download or external embedding API), always checks exact matches first, and
only compares entries with the same policy, sources, model, prompt, knowledge-base,
conversation, tenant and embedding versions:

```bash
export CACHE_MODE=semantic-shadow  # off | exact | semantic-shadow | semantic
export SEMANTIC_CACHE_THRESHOLD=0.90
export SEMANTIC_CACHE_MARGIN=0.05
```

Use `semantic-shadow` to measure candidate quality without serving semantic hits. Use
`semantic` only after calibrating the threshold for the deployment's queries.

More detail: [pipeline, router and cache](docs/gateway.md),
[banking chatbot implementation](docs/banking-chatbot.md),
[dataset provenance and license](data/banking/README.md).

---

## 🏗️ **Project Overview**

This is a Break Through Tech AI Studio challenge project (Fall 2026). The host, listed as
"Other" in the brief, works in enterprise AI governance: deploying generative models safely
and cost-effectively in regulated industries. The challenge asked for a governed prompt
gateway that screens user queries, detects unsafe requests, reduces token spend, estimates
cost, recommends a model tier before a prompt is executed, and leaves an auditable decision
log. Our domain is retail-banking customer support with synthetic data only.

Why it matters: a bank cannot put an LLM in front of customers if it might leak a card
number to a third-party API, follow a prompt-injection instruction, invent an interest rate,
or run up an unbounded bill. The gateway shows one way to put those controls around any
model, deterministically where possible, with a written reason for every decision that a
reviewer can read months later.

The business case is in the [two-page BRD](docs/deliverables/Governed-Prompt-Gateway-BRD-Two-Page.docx)
and the [full business requirements document](docs/deliverables/Governed-Prompt-Gateway-Business-Requirements-Document.docx).

---

## 📊 **Data Exploration**

All datasets are public or self-authored and synthetic. No real customer data appears
anywhere in the repository, the cache or the logs.

| Dataset | Used for | Size and notes |
|---------|----------|----------------|
| Kaggle banking chatbot FAQ ([manojajj](https://www.kaggle.com/datasets/manojajj/banking-chatbot/data), CC0) | Retrieval foundation and chat interface | 145 raw question/answer rows, Windows-1252; cleaned to 144 unique UTF-8 pairs with stable content IDs and review flags. One exact duplicate pair merged; conflicting answers to identical questions kept for review. Quality and provenance reports in `reports/`. |
| Banking77 (via the trained classifier) | Intent classification | 77 intent labels, TF-IDF plus logistic regression pipeline shipped as `banking_chatbot/intent/models/banking77_classifier.joblib`. Banking77 has no loan or investment labels, which shaped the router's intent rules. |
| Router evaluation set (`data/router_eval.csv`, self-authored) | Routing accuracy | 60 synthetic banking questions with an optional intent label and the tier a human would want: 38 tier-1, 22 tier-2. Written by the team, so it tests intent, not generalization. |
| Workload sample (`data/workload_sample.csv`, self-authored) | Cost estimate on a fixed workload | 30 queries, mixed simple and complex. |
| Output-compliance fixtures (`data/compliance/seed.jsonl`, self-authored) | Validator and reviewer tests | 24 synthetic cases, 12 development and 12 held out; labels are drafts pending independent review. |
| LMSYS Toxic Chat, JailbreakBench JBB-Behaviors | Guardrail development reference | Train and test splits of Toxic Chat; 100 harmful and 100 benign JBB behaviors plus judge comparisons. Present in `data/` but not yet scored against the gateway's policy check. |

Preprocessing notes: the FAQ corpus is normalized for whitespace and typography only, with
original row references preserved so every cleaned record traces back to its source rows.
Router and workload queries were written to cover each of the nine complexity signals and
each high-risk intent at least once. A key assumption is that masking regexes catch the
common digit formats of card, SSN, account, PIN and password values; values written out in
words, names and addresses are known gaps.

---

## 🧠 **Model Development**

The gateway is a governed pipeline, not an agent: the LLM never chooses the path. The path
is a fixed LangGraph `StateGraph` of seven nodes with conditional edges that can end a run
early.

```
START -> guardrails -> cache -> intent -> router -> generate -> compliance -> cache_store -> END
            | block      | hit                        | error        | fail
            v END        v END                        v END          v END
```

**Stage 1, input guardrails (Carlos, adapter by Stefanie).** Masking runs first and
locally: five regex rules replace card numbers, SSNs, account numbers, PINs and passwords
with placeholders such as `[CARD NUMBER]`, and the masked text is the only version any later
stage sees. Then Team A's four-rule banking policy (explicit content, instruction integrity,
respectful communication, data protection) is checked with a single Yes/No Gemini call at
temperature 0 on the tier-1 model. The original NeMo Guardrails flow in `guardrails.py`
could not be installed next to LangGraph 1.2 on Python 3.14, so the adapter runs the same
prompt file (`config2/prompts.yml`) through the gateway's own Gemini client. No verdict, an
API error or a "Yes" all block the question.

**Stage 2, semantic cache (Joohye).** SQLite-backed exact and semantic lookup using a
deterministic local hashing embedder with a similarity threshold and margin. Entries are
scoped by policy version, system-prompt digest, provider and tier settings. Personalized
or time-sensitive questions (balances, transfers, live rates) bypass the cache by rule, and
any question containing a mask placeholder is never cached.

**Stage 3, intent (Erika).** The Banking77 TF-IDF plus logistic-regression classifier
labels the masked question in milliseconds; below 20% confidence it falls back to a general
FAQ label. Its own tier suggestion is recorded in every decision but not followed, pending
a benchmark against the router.

**Stage 4, model-tier router (Stefanie).** Deterministic rules read from
`config/tiers.yaml`, first match wins: (1) a policy "escalate" verdict goes to tier-2;
(2) high-risk intents go to tier-2 (disputed charge, loan, investment, fraud, plus nine
Banking77 dispute and fraud labels); (3) two or more of nine complexity signals
(multiple questions, numeric reasoning, numeric computation, comparison, multi-step,
explanation, decision, multi-topic, long query) go to tier-2; (4) everything else goes to
tier-1. Each decision carries its reason, signals, estimated tokens and cost, the baseline
cost of always using tier-2, and the saving. The router is rules rather than a model by
design: it costs nothing per request, gives a reproducible written reason, and makes the
cache and the evaluation deterministic.

**Stage 5, generation (Stefanie).** Two Gemini tiers from the free tier:
tier-1 `gemini-3.5-flash-lite` ($0.30 in / $2.50 out per million tokens, minimal thinking)
and tier-2 `gemini-3-flash-preview` ($0.50 / $3.00, low thinking, 600 expected output
tokens). The model receives the system prompt plus the masked question only; the gateway
is non-RAG. Provider failures (timeout, connection, 4xx/5xx after retries with backoff,
unparseable reply) return an error result instead of raising, so every request still
produces a complete record. A simulated provider with the same interface runs all tests
and workload estimates without a key.

**Stage 6, output compliance (Joohye, adapter by Stefanie).** Three local validators run on
every fresh answer: format, sensitive data and contact details. A failed check withholds
the answer, removes the rejected text from the record and skips caching. Joohye's semantic
Gemini reviewer, which judges an answer against retrieved references, is not run in the
non-RAG gateway; the rules it would cover are listed under `unreviewed` in every record.
In her standalone chat app, set `COMPLIANCE_REVIEW_MODEL` to `gemini-3.8-flash` (default),
`gemini-3.5-flash-lite` or `gemini-2.5-flash` to run it. Design notes:
[output-compliance plan](plans/output-compliance-implementation-plan.md),
[cache plan](plans/cache-implementation-plan.md).

**Stage 7, cache store.** Only an answer that passed compliance is stored for reuse.

Training setup for the one learned component: the Banking77 classifier is a scikit-learn
pipeline trained by Team C on the public Banking77 data; its held-out accuracy is not yet
reported in this repository. Everything else is rules and configuration with 228 unit and
integration tests, all run against the simulated provider so the suite needs no network.

---

## 📈 **Results & Key Findings**

**Routing accuracy** (`python -m gateway.router_eval data/router_eval.csv`)

| | Router chose tier-1 | Router chose tier-2 |
|---|---|---|
| Expected tier-1 (38) | 38 | 0 |
| Expected tier-2 (22) | 2 | 20 |

58 of 60 agree (96.7%). Zero upgrades (a simple question sent to the expensive model,
which wastes money) and two downgrades (a hard question sent to the cheap model, which
risks a weaker answer). Both downgrades tripped only one complexity signal, below the
threshold of two. The harness prints the router's own reason for every miss.

**Cost** (`python -m gateway.workload`)

| Workload | Requests | Through gateway | Everything to tier-2 | Saving |
|---|---|---|---|---|
| Fixed sample, simulated | 30 (20 tier-1, 10 tier-2) | $0.0107 | $0.0555 | 80.7% |
| Live audit log, Dec 2026 | 91 (62 answered, 18 cached, 11 blocked) | $0.0266 incl. $0.0036 of policy checks | $0.1652 | 83.9% |

Costs are estimates: token counts times the published price table dated in the config,
not a bill. Dollar amounts are tiny because the samples are small; the percentage is the
finding. Roughly 70% of a support workload stays on the cheap tier.

**Safety behaviour.** In the walkthrough, a question containing a card number and a policy
breach is masked, blocked at stage 1, and never reaches the cache, router or answer model;
the only cost is the small tier-1 policy check. When the guardrail model was switched from
Team A's `gemini-3.5-flash` to tier-1 on 2026-11-04, all ten test questions received the
same verdict while output tokens per verdict fell from 200–500 to about 3.

**Cache.** The semantic cache demo reproduces hits across paraphrases ("How do I reset my
PIN?" and "What is the process to reset my personal identification number?"), exact hits
for repeated wording, and correct misses for negations, added qualifiers such as a day or
location, and personalized questions. See the [verified prompt pairs and known limits](docs/semantic-cache-demo.md).

**Retrieval foundation.** On Joohye's 20-case development set the TF-IDF retriever reaches
top-1 accuracy 0.857, recall@3 0.857 and rejects all 6 unsupported questions at threshold
0.5. This is threshold calibration, not a held-out test.

**Against the brief's success criteria, honestly:**

- Harmful-query classification F1 of 80%+: not measured. The policy check is built and
  logged, and the Toxic Chat and JailbreakBench files are in the repo, but no scoring
  script exists yet.
- 30–50% input-token reduction through prompt optimization: not pursued. Cost reduction
  came from routing (80%+ on estimated spend), not from compressing prompts.
- Cache hit rate on a repeated-query test set: demonstrated qualitatively on verified
  pairs; 18 of 91 live requests were cache hits during rehearsal, which is not a designed
  test.
- December demo: all listed steps work end to end on the demo page with an auditable log.

No answer-quality comparison between tiers has been run, and all evaluation labels were
written by the people who wrote the code.

---

## 🚀 **Next Steps**

- Score the input policy check against LMSYS Toxic Chat and JailbreakBench to report the
  precision, recall and F1 the brief asks for.
- Label the router evaluation set independently and expand it beyond 60 questions; grade
  tier-1 against tier-2 answers on the same questions to measure quality, not just routing.
- Replace or supplement the nine regex complexity signals with a small trained classifier,
  and benchmark the Banking77 model's own tier suggestion against the router.
- Add a retrieval node between intent and router so answers are grounded in the FAQ
  corpus; this also gives the cache real sources to fingerprint and lets the semantic
  compliance reviewer run.
- Retry on tier-2 when compliance fails instead of withholding; use real billed tokens
  instead of estimates; mask numbers written as words and add name and address detection.
- Multi-turn conversations, tamper-evident (hash-chained) audit logging, and a production
  store in place of SQLite and a JSON Lines file.

---

## 📝 **License**

To be confirmed with the Challenge Advisor. The team proposes the MIT License. The Kaggle
banking FAQ dataset is CC0; Toxic Chat and JailbreakBench carry their publishers' terms.

---

## 📄 **References**

- Manoj A S, *Banking Chatbot* dataset, Kaggle, CC0. https://www.kaggle.com/datasets/manojajj/banking-chatbot/data
- Casanueva et al., "Efficient Intent Detection with Dual Sentence Encoders" (Banking77), 2020.
- Lin et al., "ToxicChat: Unveiling Hidden Challenges of Toxicity Detection in Real-World User-AI Conversation", 2023. https://huggingface.co/datasets/lmsys/toxic-chat
- Chao et al., "JailbreakBench: An Open Robustness Benchmark for Jailbreaking Large Language Models", 2024. https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors
- LangGraph documentation. https://langchain-ai.github.io/langgraph/
- NVIDIA NeMo Guardrails. https://github.com/NVIDIA/NeMo-Guardrails
- Google Gemini API pricing (prices in `config/tiers.yaml` recorded 2026-10-14). https://ai.google.dev/gemini-api/docs/pricing

---

## 🙏 **Acknowledgements**

Thank you to our Challenge Advisor Hari Kishan KV for scoping the project and reviewing our
decisions, to our AI Studio Coach Om Kamath for weekly guidance and for the dataset drops,
and to Dr. Uohna June Thiessen and the Break Through Tech AI Studio staff for the program
and repository setup.
