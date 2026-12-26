# critic-refiner v2

A LangChain + OpenAI multi-agent lab that asks one question: **what kind of critic actually makes a design better?**

A Refiner agent designs a hard distributed system. Three feedback strategies review and improve it
side by side, starting from the same first draft. A blind Judge, who never sees the critics or knows
which strategy produced a design, scores every version against an anchored rubric and against
failure scenarios that nobody else is shown.


## How a run works

```
                         ┌──────────── shared by every condition ────────────┐
 problem + rubric ──▶ Architect (plan) ──▶ Refiner (initial design) ──▶ Judge (initial)
                                                │
          ┌─────────────────────────────────────┼─────────────────────────────────────┐
          ▼                                     ▼                                     ▼
      baseline                               rubric                                 panel
  generalist critic,                   one critic scoring             1. Red Team attacks the design
  free-form, no rubric                 all 8 criteria                  2. 5 specialists review their own
          │                                     │                         criteria, with the attacks in hand
          │                                     │                      3. specialists cross-review each
          │                                     │                         other's action items (endorse/object)
          │                                     │                      4. Moderator merges, decides
          │                                     │                         conflicts, writes one brief
          ▼                                     ▼                                     ▼
   Refiner revises ──▶ Judge          Refiner revises ──▶ Judge           Refiner revises ──▶ Judge
          └──────────── repeat until max rounds, target score, or a plateau ───────────┘
```

All three conditions run concurrently. Inside the panel, the specialists and their cross-reviews
also run in parallel. Every message goes onto a shared **blackboard**; agents never call each other,
so the whole collaboration can be replayed from `transcript.jsonl`.

### The panel

| Agent | Owns | Looks for |
|---|---|---|
| ledger-critic | ledger_consistency, idempotency | invariants, exactly-once effects, ordering without trusted clocks |
| scale-critic | scalability, latency_fraud | capacity maths, partitions, the hot merchant, tail latency |
| sre-critic | resilience, operability | region loss, partitions, failover, runbooks, migrations |
| compliance-critic | security_compliance | PCI scope, GDPR and RBI residency including backups and logs |
| delivery-critic | cost_delivery | cost per authorization, a 9-month plan for 12 engineers |
| red-team | (none) | concrete two-fault scenarios the design doesn't survive |
| moderator | (none) | dedupes, ranks by rubric weight and votes, decides conflicts (correctness and compliance first, then availability, latency, cost) |

### What gets measured

- **Judge score per version** (weighted 1–10) and per criterion.
- **Hidden scenarios passed**: eight failure scenarios (a 7-minute EU/US partition, a cross-region
  retry after a timeout, the FX provider down during a flash sale, and so on) that only the judge sees.
- **Critic leniency gap**: the critic's own score minus the judge's score for the same version.
- **Stop reason**: max rounds, target score reached, or a plateau.
- Tokens, calls and retries per agent.

## How LangChain is used

Every model call is a LangChain (LCEL) chain built in `llm/openai_chat.py`:

```python
prompt = ChatPromptTemplate.from_messages([("system", system_template), ("human", user_template)])
chain = prompt | ChatOpenAI(model="gpt-5.1", max_retries=5).bind(
    reasoning_effort="high",
    response_format={"type": "json_object"},   # for agents that must answer in JSON
    max_completion_tokens=32768,              # includes hidden reasoning tokens
)
message = await chain.ainvoke(variables)
```

- The prompt files in `prompts/` are converted to LangChain templates, so LangChain fills them.
- Calls are async (`ainvoke`) and run in parallel under one shared concurrency limit.
- `ChatOpenAI` handles transport retries. If a model rejects an optional parameter (for example
  `reasoning_effort` on `gpt-4.1`, `temperature` on `gpt-5.1` while it reasons, or JSON mode behind
  some gateways), the client drops it for the rest of the run and retries, so one setting doesn't
  break a long run.
- A reply cut off by the output token limit is retried with double the budget, up to 128,000 tokens.

### Choosing a model

| Model | Kind | Settings | OpenAI price per 1M tokens (in / out) | Shutdown |
|---|---|---|---|---|
| `gpt-5.1` (default) | reasoning | `CR_REASONING_EFFORT=high` (none, low, medium, high) | USD 1.25 / 10.00 | Apr 1, 2027 |
| `gpt-4.1` | non-reasoning | `CR_REASONING_EFFORT=none`; `CR_USE_TEMPERATURE=true` if you want the temperatures | USD 2.00 / 8.00 | Jan 14, 2027 |

OpenAI already lists both as deprecated, and the dates above are from its deprecations page
(Dec 2026). After a shutdown, change `CR_MODEL` to a current model; no code changes are needed.
`gpt-4.1` allows at most 32,768 output tokens, which is the Refiner's limit, so long designs fit.
- Token usage comes from LangChain's `usage_metadata` and appears per agent in the report.
- Agent output is still parsed and validated by the project's own code, with a repair turn when a
  reply doesn't match the expected shape.

## Project layout

```
critic-refiner-v2/
├── main.py                     # `uv run python main.py ...` without installing
├── pyproject.toml              # package metadata, dependencies, `critic-refiner` command, tool config
├── .env.example                # every setting with defaults; fill in OPENAI_API_KEY and use as-is
├── .gitignore                  # secrets, run output, caches, venvs, editor files
├── Makefile                    # install / dev / test / mock / run / lint / format / clean
├── src/critic_refiner/
│   ├── cli.py                  # argument parsing and the run command
│   ├── config.py               # Settings from env/.env, validation, redaction
│   ├── prompting.py            # loads prompts/*.md; renders them or converts them to LangChain templates
│   ├── prompts/                # one system+user template per agent role
│   ├── problem/
│   │   ├── statement.py        # Atlas Pay requirements, sections, hidden scenarios
│   │   └── rubric.py           # weighted criteria, score anchors, hard caps
│   ├── llm/
│   │   ├── base.py             # LLMClient interface, usage tracking
│   │   ├── openai_chat.py      # LangChain chain per call: ChatPromptTemplate | ChatOpenAI
│   │   ├── mock.py             # deterministic offline simulator for every role
│   │   └── factory.py          # one client per role: refiner, critic, judge
│   ├── agents/
│   │   ├── base.py             # call, parse JSON, self-repair on bad output
│   │   ├── authors.py          # Architect, Refiner, design document checks
│   │   ├── reviewers.py        # Critic (+cross-review), Red Team, Moderator
│   │   ├── judge.py            # blind Judge, optional multi-sample averaging
│   │   └── roster.py           # panel personas and criterion ownership
│   ├── scoring/
│   │   ├── parsing.py          # tolerant JSON extraction
│   │   ├── models.py           # typed, validated agent outputs
│   │   └── aggregate.py        # merge scores, disagreement, leniency
│   ├── orchestration/
│   │   ├── blackboard.py       # shared message board and transcript
│   │   ├── strategies.py       # baseline / rubric / panel
│   │   ├── feedback.py         # what the Refiner is shown
│   │   └── experiment.py       # the controlled experiment and stopping rules
│   └── reporting/              # console output, report.md, results.json, designs/
└── tests/                      # 60 tests; all run offline
```

## Setup

Python 3.10 or newer. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) if you don't have it:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Then:

```bash
uv sync --dev          # creates .venv and installs all deps including dev tools
```

`.env.example` is committed to the repo with safe defaults. Copy it to `.env` and add your key:

```bash
cp .env.example .env   # then set OPENAI_API_KEY in .env
```

`uv sync` creates the virtual environment automatically — no manual `python -m venv` needed. The `critic-refiner` command is available via `uv run critic-refiner` or by activating the venv first.

`.env` is git-ignored; keep your API key there or in your shell environment, never in code.

## Running

```bash
# Offline: no key, no network, finishes in about a second
uv run python main.py --mock

# Real run with the settings in .env
uv run python main.py

# Pick conditions and rounds, average three judge samples per design
uv run python main.py --conditions rubric,panel --rounds 5 --judge-samples 3

# Other commands
uv run python main.py problem       # the brief the agents see (hidden scenarios excluded)
uv run python main.py rubric        # the scoring rubric
uv run python main.py conditions    # what each condition does
```

With the package installed, `uv run critic-refiner` and `uv run python -m critic_refiner` work the same way.

Each run writes a folder under `runs/`:

```
runs/20261225-130000-openai/
├── report.md            # summary tables, per-criterion and per-scenario results, usage
├── results.json         # everything in machine-readable form (no API key)
├── transcript.jsonl     # every blackboard post, in order, with references
├── plan.md  problem.md  rubric.md
└── designs/shared/v1.md, designs/<condition>/v2.md ...
```

### Cost and time

With the defaults (three conditions, four versions each) a run makes about 63 model calls: 3 shared,
3 per revision for `baseline` and `rubric`, and 14 per revision for `panel`. Designs are long
documents, so expect a few hundred thousand tokens; with `gpt-5.1`, reasoning tokens are billed as
output. To cut cost, lower `CR_REASONING_EFFORT`, turn off `CR_PANEL_DEBATE`, or run fewer conditions. `CR_MAX_CONCURRENCY` caps parallel calls
across all agents if you hit rate limits.

## Configuration

Every setting can be set in `.env` or the environment; CLI flags override them. See `.env.example`.

| Variable | Default | Meaning |
|---|---|---|
| `CR_PROVIDER` | `openai` | `openai` or `mock` |
| `OPENAI_API_KEY` | – | required for `openai` |
| `CR_OPENAI_BASE_URL` | – | optional OpenAI-compatible endpoint (`OPENAI_BASE_URL` also works) |
| `CR_MODEL` | `gpt-5.1` | default model for every role (`gpt-4.1` is the alternative) |
| `CR_REFINER_MODEL` / `CR_CRITIC_MODEL` / `CR_JUDGE_MODEL` | `CR_MODEL` | per-role overrides |
| `CR_REASONING_EFFORT` | `high` | `none`, `low`, `medium` or `high` for `gpt-5.1`; use `none` for `gpt-4.1` |
| `CR_USE_TEMPERATURE` | `false` | send the temperatures below; reasoning models usually reject them |
| `CR_USE_RESPONSES_API` | `false` | use the Responses API instead of Chat Completions |
| `CR_CONDITIONS` | `baseline,rubric,panel` | which strategies to compare |
| `CR_ROUNDS` | `4` | design versions per condition, including v1 |
| `CR_TARGET_SCORE` | `9.0` | stop a condition once the judge reaches this |
| `CR_MIN_IMPROVEMENT`, `CR_PATIENCE` | `0.15`, `2` | stop after this many revisions that gain less than this |
| `CR_JUDGE_SAMPLES` | `1` | independent judge calls averaged per design (1–5) |
| `CR_MAX_ACTION_ITEMS` | `6` | cap on items in a critique or the moderator's brief |
| `CR_PANEL_DEBATE` | `true` | run the panel's cross-review phase |
| `CR_*_TEMPERATURE` | 0.7 / 0.3 / 0.0 | refiner / critics / judge (only with `CR_USE_TEMPERATURE=true`) |
| `CR_MAX_CONCURRENCY` | `4` | parallel API calls |
| `CR_REQUEST_TIMEOUT_S`, `CR_MAX_RETRIES` | `900`, `5` | per call; the OpenAI SDK inside `ChatOpenAI` retries rate limits and server errors |
| `CR_OUTPUT_DIR` | `runs` | where run folders go |
| `CR_SEED` | `7` | mock simulator seed |
| `CR_LOG_LEVEL` | `INFO` | `WARNING` is quieter |

## Testing

```bash
uv run pytest        # or: make test
```

The tests cover the rubric and problem integrity, JSON extraction and validation, config loading
and redaction, the blackboard, the LangChain client (chain building, JSON mode, parameter fallback)
against fake LangChain modules, the same client against the real `langchain-openai` and `openai`
libraries talking to a local stand-in for the OpenAI API (skipped when LangChain isn't installed), a check that every prompt renders identically through LangChain, the agents'
self-repair loop, and full mock runs of every condition through the CLI.

### About the mock

`--mock` replaces every model with a deterministic simulator so you can check the whole pipeline,
the reports and the tests without a key. Its behaviour is a simple model: a design "covers"
requirement IDs, critics point at uncovered ones, the refiner fixes a few per round, and the judge
scores coverage. Critic leniency in the mock is hard-coded. **Mock numbers say nothing about real
critics.** Only an `openai` run tests the hypothesis.

## Design notes

- **Fair comparison.** All conditions share the plan, the initial draft and the initial judgment; only the
  feedback strategy differs.
- **No teaching to the test.** Hidden scenarios are only in the judge's prompt.
- **Robust agent output.** Every structured reply is parsed and validated; a malformed reply is
  sent back to the model with the error once or twice before the agent gives up. If one panel
  critic fails, the round continues with the others; if a whole condition fails, the other
  conditions still finish and the report marks it.
- **Extending it.** Add a problem to `problem/statement.py`, a strategy class to
  `orchestration/strategies.py` (register it in `STRATEGIES`), or a provider by implementing
  `LLMClient` and wiring it in `llm/factory.py`.
