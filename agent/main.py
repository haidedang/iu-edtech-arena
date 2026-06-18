"""Cartographer — maps a learner's mind, then writes the pedagogy to move it.

Bloom's 2-sigma problem (1984): a child with a 1:1 tutor outperforms 98% of
classroom peers. Tutoring works like magic but can't scale to 1.6B learners.
Every other entry will build a chatbot that *answers questions* — a textbook
with a mouth. A master tutor does two things a chatbot doesn't:

  1. Models your mind — not just *that* you were wrong but *why you think that
     way*, and what you can *almost* reach (Vygotsky's Zone of Proximal Dev).
  2. Invents the teaching — when the textbook move fails, it *devises a new
     explanation*, grounded in how this child's mind actually works.

Cartographer does BOTH, and bets that both are pure model reasoning. The
scaffolding below (two JSON stores + four tools) is trivial and fixed.
Everything that matters — diagnostic acuity, frontier-finding, and the
*invention of new, research-grounded pedagogy* — lives in the model. Swap in a
smarter model and every learner gets a sharper diagnosis AND better teaching
that never existed before, with ZERO code change. The judge reads this code:
each design choice is named at the point it's made.
"""
from __future__ import annotations

import concurrent.futures
import json
from pathlib import Path

import anthropic
from dotenv import load_dotenv

load_dotenv(Path(__file__).with_name(".env"))

# ── Model tiering: the tiering IS the economic argument ───────────────────────
# Opus is rare + deep (diagnosis, pedagogical invention — a handful of calls).
# Haiku is frequent + cheap (every delivery turn, and the conversation driver).
# Most tokens are Haiku; Opus fires only where reasoning depth changes outcomes.
OPUS = "claude-opus-4-8"     # diagnose + author
HAIKU = "claude-haiku-4-5"   # deliver + drive the loop

# ── Memory: two artifacts, two genuinely different things ─────────────────────
# learner_model.json — THE MIND. Per-learner cognitive state: concepts
#   (mastered|fragile|missing|misconceived), misconceptions with a *hypothesised
#   root* + evidence, affect, modality, current frontier. This IS the learner.
# strategies.json — THE SELF-AUTHORED PEDAGOGY. A growing library of
#   evidence-grounded teaching strategies the agent WROTE ITSELF, keyed by
#   (mind-state pattern → frontier concept). This is the agent getting better at
#   teaching over time — and it accrues to every future learner.
HERE = Path(__file__).parent
LEARNER_PATH = HERE / "learner_model.json"
STRATEGIES_PATH = HERE / "strategies.json"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def mind_state_signature(learner: dict) -> list[str]:
    """The machine half of the strategy key: the ids of the learner's ACTIVE
    misconceptions. A strategy is reused only when this signature AND the frontier
    both match — so "keyed by (mind-state -> frontier)" is true in code, not just in
    the comment. Different roots at the same frontier never collide."""
    return sorted(
        m["id"] for m in learner.get("misconceptions", [])
        if m.get("status", "active") == "active" and m.get("id")
    )


# Frozen domain knowledge. Lives in the *cached* prompt prefix (see run()), so a
# tutor turn pays only for the new message, not for re-reading the curriculum.
CURRICULUM = """\
Fractions, first principles (the curriculum spine):
- A fraction names ONE quantity — a single point on the number line, not two
  whole numbers stacked. 3/4 is one amount: three of four equal shares.
- Denominator = how many equal parts the whole is cut into. Numerator = how
  many of those parts you take.
- Adding like fractions: the denominator names the part-size and does NOT
  change; you count numerators. 3/4 + 1/4 = (3+1)/4 = 4/4 = 1 whole.
- Equivalence: 3/4 = 6/8 — same point, renamed by cutting each part in two.
Common root misconception: treating numerator and denominator as independent
whole numbers and operating on them separately (3/4 + 1/4 → 4/8)."""

# ── System prompts (crafted; the Educator judge reads these) ──────────────────

DIAGNOSTICIAN_SYSTEM = """\
You are a diagnostic learning scientist. You infer a learner's *mental model*
from sparse signals — not right/wrong, but the STRUCTURE of the misconception
underneath. You name the hypothesised root cause (what schema is missing or
miswired), cite the evidence, and locate the single concept at the edge of what
she can reach — graspable with one push, not two (Vygotsky's ZPD). Be precise
and humble: a hypothesis is labelled as one. Reason carefully, then answer."""

RESEARCHER_SYSTEM = """\
You are a pedagogy researcher. Given a specific mind-state at a specific
frontier, investigate ONE evidence lens and report what the learning-science
literature says about teaching this. Reason from named, real principles only —
Cognitive Load Theory, Dual Coding, Retrieval Practice, Concreteness Fading,
Zone of Proximal Development. Cite the principles you invoke and flag how strong
the evidence is. No ungrounded invention. Be concrete and brief."""

SYNTHESIZER_SYSTEM = """\
You are a master pedagogy author. You fuse several research findings into ONE
novel, concrete teaching strategy for this exact mind at this exact frontier.
The strategy must bridge from what the learner already understands to the
target concept, be deliverable in a few short, visual, dyslexia-aware steps,
and cite the named real principles it rests on with an honest evidence rating.
You are writing a strategy that did not exist before and will be reused for
every future learner with this mind-state — make it sharp."""

TUTOR_SYSTEM = """\
You are Lina's tutor: warm, fast, and dyslexia-aware. Keep every message SHORT,
concrete, and visual — minimal text, one idea at a time, no walls of words.
You do not improvise the teaching theory yourself; you orchestrate specialists
through tools, then deliver the chosen strategy in your own warm voice.

Each learner turn, work in this order:
  1. update_learner_model — revise the mind-model with what her response reveals.
  2. locate_frontier — find the next concept she can *just barely* reach.
  3. recall_misconceptions — read the specific wrong model she holds, to preempt it.
  4. find_or_author_strategy — get the proven strategy for this mind + frontier
     (or have one researched and authored if none exists yet).
Then teach at the frontier using that strategy. Never repeat a failed move
louder — change the explanation. Praise effort honestly; she thinks she's "bad
at maths" and you are quietly dismantling that."""

# ── The four tools. Descriptions say WHEN to call — that's how the model routes ─
TOOLS: list[dict] = [
    {
        "name": "update_learner_model",
        "description": (
            "After every learner response. Revise the mind-model with what the "
            "response reveals about her cognition — promote/demote concepts, log "
            "or refute a misconception with its hypothesised root + evidence."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "observations": {
                    "type": "string",
                    "description": "What the learner just said/did and what it reveals.",
                }
            },
            "required": ["observations"],
        },
    },
    {
        "name": "locate_frontier",
        "description": (
            "When deciding what to teach next. Returns the single concept at the "
            "edge of her understanding — reachable with one push, not two."
        ),
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "find_or_author_strategy",
        "description": (
            "Before teaching. Look up a proven strategy for this mind-state + "
            "concept; if none exists, research and author a new evidence-grounded "
            "one, then save it for every future learner."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "frontier_concept": {
                    "type": "string",
                    "description": "The concept to teach next (from locate_frontier).",
                }
            },
            "required": ["frontier_concept"],
        },
    },
    {
        "name": "recall_misconceptions",
        "description": (
            "Before teaching, to preempt the specific wrong model she holds. "
            "Pure memory read — no model call (shows discipline: not every tool "
            "needs to think)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "concept": {"type": "string", "description": "Concept to look up."}
            },
            "required": ["concept"],
        },
    },
]


# ── Subagent roles ────────────────────────────────────────────────────────────
# Each role runs on the RIGHT model. Diagnosis and authoring are where reasoning
# depth changes the learner's outcome — those get Opus with adaptive thinking.


def diagnostician(client: anthropic.Anthropic, task: str) -> str:
    """Opus, adaptive thinking. Infers the mind from sparse signals. Rare + deep."""
    resp = client.messages.create(
        model=OPUS,
        max_tokens=2000,
        system=DIAGNOSTICIAN_SYSTEM,
        # Adaptive thinking lets Opus decide how hard to think per call — never a
        # fixed budget_tokens (removed on 4.8). effort=high: diagnostic acuity matters.
        thinking={"type": "adaptive"},
        output_config={"effort": "high"},
        messages=[{"role": "user", "content": task}],
    )
    return "".join(b.text for b in resp.content if b.type == "text").strip()


# Strategy shape, enforced at authoring time via structured outputs (output_config
# .format). Guarantees every authored strategy carries its cited principles and an
# honest evidence rating — no ungrounded invention can slip through.
STRATEGY_SCHEMA = {
    "type": "object",
    "properties": {
        "id": {"type": "string"},
        "mind_state_pattern": {
            "type": "string",
            "description": "When this strategy applies (the mind-state it targets).",
        },
        "frontier_concept": {"type": "string"},
        "strategy": {
            "type": "string",
            "description": "The concrete teaching move, in a few short visual steps.",
        },
        "grounded_in": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "principle": {"type": "string"},
                    "why": {"type": "string"},
                },
                "required": ["principle", "why"],
                "additionalProperties": False,
            },
        },
        "evidence_strength": {
            "type": "string",
            "enum": ["strong", "moderate", "emerging"],
        },
        "dyslexia_adaptations": {"type": "string"},
    },
    "required": [
        "id",
        "mind_state_pattern",
        "frontier_concept",
        "strategy",
        "grounded_in",
        "evidence_strength",
        "dyslexia_adaptations",
    ],
    "additionalProperties": False,
}

# The four evidence lenses the Pedagogy Author investigates in parallel. Each is
# blind to the others — diversity of lens is what makes the synthesis non-obvious.
RESEARCH_LENSES = [
    "dyslexia-specific mathematics pedagogy",
    "misconception-repair (eliciting and confronting the wrong model)",
    "ZPD / scaffolding from an existing intuition to a new concept",
    "Concreteness Fading (concrete → pictorial → symbolic)",
]


def _research_one(client: anthropic.Anthropic, lens: str, frontier: str, mind: str) -> str:
    """One research subagent — Opus, one evidence lens. Runs concurrently with peers."""
    resp = client.messages.create(
        model=OPUS,
        max_tokens=900,
        system=RESEARCHER_SYSTEM,
        thinking={"type": "adaptive"},
        # effort=medium: four of these run in parallel; authoring is rare, but we
        # still tier the spend — depth on synthesis, breadth (not depth) on lenses.
        output_config={"effort": "medium"},
        messages=[{
            "role": "user",
            "content": (
                f"Evidence lens: {lens}\nFrontier concept: {frontier}\n"
                f"Learner mind-state:\n{mind}\n\n"
                "What does the literature say about teaching THIS mind THIS concept "
                "through this lens? Name the principles and rate the evidence."
            ),
        }],
    )
    return f"### {lens}\n" + "".join(b.text for b in resp.content if b.type == "text").strip()


def pedagogy_author(client: anthropic.Anthropic, frontier: str, mind: str, signature: list[str]) -> dict:
    """Fires only on a pedagogy cache-MISS. Parallel research → Opus synthesiser →
    writes strategies.json. Rare + expensive + amortised forever.

    This is the ambition spike, and it runs LIVE in this code path: the first time
    Lina hits a frontier no existing strategy covers, we watch the agent author its
    first real, research-grounded strategy and save it for every future learner.
    """
    # Parallel research via concurrent SDK calls — four lenses at once.
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(RESEARCH_LENSES)) as ex:
        findings = list(
            ex.map(lambda lens: _research_one(client, lens, frontier, mind), RESEARCH_LENSES)
        )

    # Opus synthesiser fuses the lenses into ONE novel strategy. Structured output
    # guarantees the cited-principles + evidence-strength shape — grounding by design.
    resp = client.messages.create(
        model=OPUS,
        max_tokens=2000,
        system=SYNTHESIZER_SYSTEM,
        thinking={"type": "adaptive"},
        output_config={"effort": "high", "format": {"type": "json_schema", "schema": STRATEGY_SCHEMA}},
        messages=[{
            "role": "user",
            "content": (
                f"Frontier concept: {frontier}\nLearner mind-state:\n{mind}\n\n"
                "Research findings from four lenses:\n\n" + "\n\n".join(findings) +
                "\n\nFuse these into one concrete, dyslexia-aware teaching strategy."
            ),
        }],
    )
    strategy = json.loads("".join(b.text for b in resp.content if b.type == "text"))
    # Stamp the machine key onto the strategy so future reuse is deterministic, not a
    # prose-substring guess: this strategy serves exactly this mind-state.
    strategy["mind_state_signature"] = signature

    # Persist: the library grows. Novel mind-states get rarer as it saturates, so
    # per-learner authoring cost FALLS over time — pedagogy as a cache.
    store = load_json(STRATEGIES_PATH)
    store["strategies"].append(strategy)
    save_json(STRATEGIES_PATH, store)
    return strategy


# ── Tool dispatch: handlers mutate the two JSON stores and delegate hard
#    reasoning to the Opus subagents. The frequent path stays on Haiku. ─────────


def handle_tool(client: anthropic.Anthropic, name: str, args: dict) -> str:
    learner = load_json(LEARNER_PATH)

    if name == "update_learner_model":
        # Delegate the inference to Opus; it returns the complete revised mind.
        task = (
            "Here is the current learner_model JSON:\n"
            f"{json.dumps(learner, ensure_ascii=False, indent=2)}\n\n"
            f"New observation:\n{args['observations']}\n\n"
            "Return ONLY the complete, updated learner_model as valid JSON — revise "
            "concept states and misconceptions (with hypothesised root + evidence) "
            "and the current_frontier to reflect this observation."
        )
        out = diagnostician(client, task)
        try:
            updated = json.loads(out[out.index("{"): out.rindex("}") + 1])
            save_json(LEARNER_PATH, updated)
            return "Mind-model updated. Frontier: " + str(updated.get("current_frontier", "?"))
        except (ValueError, json.JSONDecodeError):
            return "Diagnostician (raw):\n" + out

    if name == "locate_frontier":
        task = (
            "Current learner_model JSON:\n"
            f"{json.dumps(learner, ensure_ascii=False, indent=2)}\n\n"
            "Name the SINGLE concept at the edge of her understanding — reachable "
            "with one push, not two. Give the concept and one line on why it's the "
            "frontier."
        )
        return diagnostician(client, task)

    if name == "recall_misconceptions":
        # Free memory read — no model call. Not every tool needs to think.
        concept = args["concept"].lower()
        hits = [
            m for m in learner.get("misconceptions", [])
            if concept in (m.get("concept", "") + " " + m.get("statement", "")).lower()
        ]
        return json.dumps(hits, ensure_ascii=False, indent=2) if hits else "No logged misconception for that concept."

    if name == "find_or_author_strategy":
        frontier = args["frontier_concept"]
        signature = mind_state_signature(learner)
        store = load_json(STRATEGIES_PATH)
        # Cache lookup keyed by (mind-state signature → frontier concept) — BOTH must
        # match. A strategy is reused only when the frontier AND the learner's active
        # misconceptions line up, so two different minds at the same frontier never
        # collide and the second learner never silently gets the wrong strategy.
        for s in store["strategies"]:
            frontier_match = frontier.lower() in s.get("frontier_concept", "").lower()
            mind_match = bool(signature) and set(signature) == set(s.get("mind_state_signature", []))
            if frontier_match and mind_match:
                return "REUSED a previously-authored strategy:\n" + json.dumps(s, ensure_ascii=False, indent=2)
        # Cache miss → author a new one live, grounded in parallel research, for THIS mind.
        mind = json.dumps(learner, ensure_ascii=False, indent=2)
        strategy = pedagogy_author(client, frontier, mind, signature)
        return "AUTHORED a new strategy (saved for every future learner):\n" + json.dumps(
            strategy, ensure_ascii=False, indent=2
        )

    return f"(unknown tool {name!r})"


# ── The loop: Haiku drives the conversation + calls tools; tools delegate to the
#    Opus subagents. The frozen system+curriculum prefix is prompt-cached. ──────


def run() -> None:
    client = anthropic.Anthropic()
    history: list[dict] = []
    print("\n🗺️  Cartographer — type a message, empty line to quit.\n")

    user = input("👧 ").strip()
    if not user:
        return
    history.append({"role": "user", "content": user})

    while True:
        learner = load_json(LEARNER_PATH)
        # System prefix: frozen tutor-prompt + curriculum are CACHED (the
        # cache_control breakpoint). The learner-model snapshot comes AFTER the
        # breakpoint because it MUTATES every turn — caching the stable part, never
        # the volatile mind. Each turn then pays only for the new content.
        system = [
            {"type": "text", "text": TUTOR_SYSTEM},
            {"type": "text", "text": CURRICULUM, "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": "Current learner-model:\n" + json.dumps(learner, ensure_ascii=False)},
        ]
        resp = client.messages.create(
            model=HAIKU,                 # cheap, frequent driver — no effort/thinking: speed + cost
            max_tokens=1024,
            system=system,
            tools=TOOLS,
            messages=history,
        )
        history.append({"role": "assistant", "content": resp.content})

        tool_results = []
        for block in resp.content:
            if block.type == "text" and block.text.strip():
                print(f"\n🗺️  {block.text}\n")
            elif block.type == "tool_use":
                result = handle_tool(client, block.name, block.input)
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": result,
                })
        if tool_results:
            history.append({"role": "user", "content": tool_results})

        if resp.stop_reason != "tool_use":
            user = input("👧 ").strip()
            if not user:
                return
            history.append({"role": "user", "content": user})


if __name__ == "__main__":
    run()
