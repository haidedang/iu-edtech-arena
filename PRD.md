# PRD — Cartographer

*Maps a learner's mind, then writes the pedagogy to move it — grounded in research.*

> Build spec for `agent/main.py`. The judge reads code + PITCH, not runtime —
> so every design choice below must be **legible in the code**.

## The bet (Impact × Ambition, fused)

Bloom's **2-sigma problem** (1984): a child with a 1:1 tutor outperforms the
classroom child by two standard deviations — the average tutored student beats
98% of conventionally-taught students. It is the largest unsolved problem in
education: 1:1 tutoring *works like magic* but is economically impossible for
1.6 billion learners.

Every other entry will build a **chatbot that answers questions** — a textbook
with a mouth. A real master tutor does two things a chatbot doesn't:

1. **Models your mind** — knows not just *that* you were wrong but *why you think
   that way*, what you can *almost* reach, and teaches at that edge (Vygotsky's
   Zone of Proximal Development).
2. **Invents the teaching** — when the textbook move fails, a great tutor doesn't
   repeat it louder. They *devise a new explanation*, grounded in how this child's
   mind actually works.

Cartographer does **both**, and bets that both are pure model reasoning. The
scaffolding (two JSON stores + four tools) is trivial and fixed. Everything that
matters — diagnostic acuity, frontier-finding, and **the invention of new,
research-grounded pedagogy** — lives in the model. Swap in a smarter model and
every learner gets a sharper diagnosis *and better teaching that never existed
before*, with **zero code change**. That is where AI is going: from *answer the
question* → *understand the student* → *invent how to teach them*.

## The learner (be specific) — Lina, full depth

**Lina, 12, dyslexic, convinced "I'm bad at maths."** Stuck on fractions — not
from laziness, from one **root misconception**: she reads `3/4` as two separate
whole numbers (she'll say `3/4 + 1/4 = 4/8`). Cartographer builds her mind-model,
finds she understands *sharing/division* intuitively — and when no standard
fractions lesson fits a dyslexic child holding *that* exact misconception, it
**researches and authors a new strategy** that bridges from her sharing intuition.
She gets unstuck at the **cause**, not the symptom — and "bad at maths" cracks.

We go deep on **one mind**, not wide on a class. Depth is the legible proof of the
theory-of-mind bet; scale is the "Why it scales" story, not the code.

## What the agent does — the loop

Every learner turn, in order:

1. **Diagnose** — what does this response reveal about her *mental model*? (not
   right/wrong — the structure of the misconception underneath)
2. **Locate the frontier** — the next concept she can *just barely* reach.
3. **Find or author the pedagogy** — is there a proven strategy for *this mind at
   this frontier*? If yes, reuse it. If not, **research it and write a new one.**
4. **Teach at the frontier** — deliver the strategy, dyslexia-aware (short,
   concrete, visual).

## Architecture (the Engineer lens — make it obvious)

### Memory — two artifacts, two different things
- **`learner_model.json` — the mind.** Per-learner state: concepts
  (`mastered|fragile|missing|misconceived`), misconceptions with *hypothesised
  root* + evidence, affect, modality, current frontier. *This is the learner.*
- **`strategies.json` — the self-authored pedagogy.** A growing library of
  evidence-grounded teaching strategies the agent **wrote itself**, keyed by
  `(mind-state pattern → frontier concept)`, each tagged with the research
  principles it rests on. *This is the agent getting better at teaching over time.*

### Subagent topology (three roles, each on the right model)
- **Diagnostician** — `claude-opus-4-8`, `thinking={"type":"adaptive"}`. Infers
  the mind from sparse signals. **Rare + deep.**
- **Pedagogy Author** — fires only on a *pedagogy cache-miss*: spawns **parallel
  research subagents**, each investigating one evidence lens (dyslexia-specific
  math pedagogy · misconception-repair · ZPD/scaffolding · concreteness-fading),
  then an Opus **synthesizer** fuses them into one novel strategy and **writes it
  to `strategies.json`.** **Rare + expensive + amortized forever.**
  - **Grounding (locked, A):** research agents reason from the model's
    *internalized learning-science literature*; every authored strategy **must
    cite the named, real principles it rests on** (Cognitive Load Theory, Dual
    Coding, Retrieval Practice, Concreteness Fading, ZPD) and flag its evidence
    strength — no ungrounded invention. A `web_search` tool is left as a
    **commented stretch hook** (conference wifi is unreliable; the judge reads
    code, not runtime, so internalized + principle-cited grounding is the robust
    default).
- **Tutor** — `claude-haiku-4-5`. Warm, fast, dyslexia-aware delivery of the
  chosen strategy. **Frequent + cheap.**

### Tools (descriptions say WHEN to call)
- `update_learner_model(observations)` — *After every learner response. Revise the
  mind-model with what the response reveals about her cognition — promote/demote
  concepts, log or refute a misconception with its hypothesised root.* → Diagnostician
- `locate_frontier()` — *When deciding what to teach next. Return the single
  concept at the edge of her understanding — reachable with one push, not two.* → Diagnostician
- `find_or_author_strategy(frontier_concept)` — *Before teaching. Look up a proven
  strategy for this mind-state + concept; if none exists, research and author a new
  evidence-grounded one, then save it for every future learner.* → Pedagogy Author
- `recall_misconceptions(concept)` — *Before teaching, to preempt the specific
  wrong model she holds.* → free memory read (no model call — shows discipline)

## Economics (the Economist lens) — author once, deliver a million times
- **Tiering:** Opus only on diagnosis + authoring (a handful of calls); Haiku on
  every delivery turn. Most tokens are Haiku.
- **Pedagogy as cache:** authoring a strategy is expensive *once*; it's then reused
  across this learner **and every future learner with the same mind-state**. The
  library converges — novel mind-states get rarer as it grows, so per-learner cost
  *falls over time*.
- **Prompt caching:** learner-model + curriculum cached → each turn pays only the
  delta.
- **Batch (scale):** nightly class-wide re-diagnosis on the Batch API (50% off),
  off the hot path.
- Result: **cents per learner-session**, trending toward fractions of a cent as the
  pedagogy library saturates.

## Ambition (the Futurist lens)
Most tutors get better when the *teacher* learns. Cartographer gets better when the
*model* learns — and it compounds twice: a smarter model gives every learner a
sharper mind-model **and invents better, research-grounded pedagogy that didn't
exist**, which then accrues to the whole population. The fixed code is thin; the
ceiling is the model's theory of mind and its capacity for original, grounded
pedagogical invention. **We aimed the architecture at the curve, not at today.**

## Build plan for `agent/main.py`
1. `learner_model.json` (seeded with Lina) + `strategies.json` (**starts empty,
   B**, with **one commented example strategy** showing the shape — we watch it
   author its first real strategy live in the code path).
2. Crafted system prompts: `DIAGNOSTICIAN_SYSTEM` (Opus), `RESEARCHER_SYSTEM` +
   `SYNTHESIZER_SYSTEM` (Pedagogy Author), `TUTOR_SYSTEM` (Haiku).
3. Four tools above; `handle_tool` mutates the two JSON stores and delegates hard
   reasoning to the Opus subagents; parallel research via concurrent SDK calls.
4. Loop: Tutor(Haiku) drives the conversation + calls tools; tools delegate to
   Diagnostician / Pedagogy Author; learner-model block prompt-cached.
5. Comments that **name the design choice** at each step — the judge reads this.

## PITCH.md (≤150 words) — outline
Problem: Lina + Bloom 2σ. Approach: a living learner-model + ZPD teaching, and a
self-authoring pedagogy engine grounded by parallel research agents — Opus
diagnoses & invents, Haiku teaches. Why it scales: Haiku-bulk + Opus-rare +
pedagogy-as-cache (author once, deliver to millions) + the theory-of-mind &
pedagogical-invention compounding bet.

## Locked decisions ✔ (PRD frozen — build against this)
1. **Name:** Cartographer.
2. **Learner:** Lina, 12, dyslexic, fractions root-misconception — **one mind,
   full depth.** No teacher/class layer in code.
3. **Ambition spike:** the agent **writes its own pedagogy** via parallel research
   subagents → Opus synthesizer → `strategies.json`.
4. **Research grounding (A):** internalized learning-science, every strategy cites
   named real principles + evidence strength; `web_search` = commented stretch hook.
5. **Pedagogy library (B):** `strategies.json` starts **empty + one commented
   example shape**; first real strategy is authored live in the code path.
6. **Models:** Opus `claude-opus-4-8` (diagnose + author), Haiku
   `claude-haiku-4-5` (deliver). Adaptive thinking, never `budget_tokens`.
7. **Four tools**, three subagent roles, two JSON memory stores — as specified.
8. **Constraint:** don't gold-plate; the judge reads code + PITCH; comments name
   the design choice at each step.
