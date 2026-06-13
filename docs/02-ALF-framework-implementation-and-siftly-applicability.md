# ALF: Framework Design, Implementation Validation, and Applicability to Siftly's X Data

**Scope.** This report (1) describes how the **Authority Learning Framework (ALF)** from
*Discovery of Topical Authorities in Instagram* (Pal, Herdağdelen, Chatterji, Taank, Chakrabarti — WWW 2016)
is designed; (2) validates the current Python implementation in `src/topical_authority_discovery/` against the
paper, stage by stage; and (3) proposes how the algorithm could be applied to the X/Twitter account data
collected by **Siftly** (`tool-siftly/`).

See [`01-ALF-report-plan.md`](./01-ALF-report-plan.md) for the steps and evidence sources behind this report.

---

## Part 1 — How the ALF framework is designed

### 1.1 Problem and core hypothesis

Instagram has terse text but rich images, so classic text/activity-based authority signals are weak or
misleading (celebrities post generic content; trending hashtags like `tbt`, `like4like` swamp topical ones).
ALF sidesteps this by deriving authority from **who follows you, and what those followers say they're interested
in** — not from what you post.

> **Hypothesis 1.** *An authority on topic `t` has a significantly higher proportion of followers interested in `t`.*

> **Observation 1.** *Users tend to follow at least some accounts matching the interests stated in their biographies.*

Together these justify inferring an account's authority from the *self-reported interests of its follower base*.

### 1.2 Four design choices (§3)

1. **Topic vocabulary from Wikipedia.** Each canonical topic is a Wikipedia page. This keeps niche topics
   separate (origami stays distinct from art), gives a canonical form (merges `lakers` / `l.a. lakers`),
   enables whitelist/blacklist via Wikipedia categories, and makes ground-truth verification easy.
2. **Interests from user biographies, not activity.** Bios change rarely and are independent of login/activity,
   avoiding sparsity (I1), trending/agenda noise (I2), and friends-&-family noise (I3) that plague
   consumed/produced content.
3. **One-to-one authority→topic mapping (Eq.2).** A user is an authority on **at most one** topic, to stop
   popular accounts from dominating many topics. (A user may still *have* many interests; only the *authority*
   assignment is restricted.) Precision is prioritised over coverage.
4. **Interpretable propagation.** `(u→x) ∧ Authority(x,t) ⇒ Interest(u,t)` (Eq.1) — explainable recommendations.

### 1.3 The algorithm (§4): three stages

ALF splits the problem into three independently testable stages (Fig. 3):

#### Stage 1 — Topic vocabulary & user interests (§4.1)
From top-level Wikipedia categories, an expert **whitelists** relevant categories. A **named-entity / entity-linking**
model extracts entities from each bio and keeps those in a whitelisted category, yielding high-precision interests
`I(u)`. The topic set is `T = ⋃_u I(u)`.

#### Stage 2 — Interest propagation over the follower graph (§4.2)
Given the follower graph `G=(V,E)` (edge `u→v` means *u follows v*) and a clamped interest matrix `Sc`
(`Sc[t,u]=1` if `t ∈ I(u)`), ALF learns authority scores. Naïve label propagation is rejected because it
conflates authority with interest and is expensive. Instead ALF minimises an objective (Eq.3) that separates:

- **explainable** authority `Fe` (from *known/clamped* interests `Sc` of direct followers), and
- **broader/inferred** authority `Fi` (from inferred interests `Si` propagated over paths),

traded off by `α`, `β`, and combined as **`F = Fe + γ·Fi`** (γ tunes explainability vs breadth).
**Theorem 1** gives the closed form (with `M = P→P←`, `κ`, and a matrix inverse `(I−κM)⁻¹`).

Because matrix inversion doesn't scale, the paper proposes **Algorithm 1 — a 3-pass instantiation** that
corresponds to the regime `β ≪ α ≪ 1, γ = 1` (Corollary 2):

| Pass | Formula | Meaning |
|------|---------|---------|
| **1** | `Fe_v = (1/min_v) · Σ_{u→v, I(u)≠∅} Sc_u`, where `min_v = #{u : u→v ∧ I(u)≠∅}` | fraction of *interest-bearing* followers of `v` per topic |
| **2** | `Si_u = (1/n^out_u) · Σ_{u→v} Fe_v` | re-estimate each user's interests from whom they follow (coverage→all users) |
| **3** | `Fi_v = (1/n^in_v) · Σ_{u→v} Si_u` | label score from inferred interests of all followers |
| **Return** | **`F = Fe + Fi`** (Corollary 2: γ=1) | final authority matrix |

This runs in `O(|T|·|E|)` over just 3 passes and parallelises well.

#### Stage 3 — Estimating topical authorities (§4.3)
Raw `F` favours popular topics, so three sub-steps refine it:

1. **Per-topic z-score normalisation (§4.3.1).** Rows of `F` are log-normal (Observation 2). With `L = log F`,
   per-topic mean `μ` and std `σ`, **`ZF_u = diag(σ)⁻¹ (L_u − μ)`** (Eq.6).
2. **Weighted z-score (§4.3.2).** Plain `ZF` over-promotes low-popularity accounts, so weight by topical
   follower mass: **`wZF_u = diag(ZF_u · log(n^in_u F_u)ᵀ)`** (Eq.8). Topic assignment is `argmax_t wZF`.
3. **False-positive elimination (§4.3.3).**
   - **FP1 (tail users, low wZF):** per-topic percentile threshold `θ_t = wZF_{t,q_t}`, `q_t = ⌊(ρ/100)·n_t⌋`,
     with **popularity-bucketed** percentiles — `τ·ρ_pop = ρ_mid = ρ_tail/τ`, `ρ_mid = 60`, `τ = 1.5`
     (popular topics filtered *less* aggressively, tail topics *more*).
   - **FP2 (celebrities, high wZF):** **voting** — keep assignment `(x,t)` iff topic `t` is within the
     **top-k of *both*** the user's `F` and `ZF` rankings (across that user's topics); empirically `k = 5`.

Total complexity `O(|T|·(|V|+|E|))`.

### 1.4 Recommender (§5) and evaluation (§6)
A downstream recommender (Algorithm 2) measures a user's *enthusiasm* for `t` = number of `t`-authorities she
follows, and recommends the top unfollowed authorities. Evaluation: live A/B tests (ALF beats NN/MF/Hybrid/Graph
baselines on CTR & conversion), a curated 25-topic precision/recall benchmark (ALF best on both), and a 24,000-account
manual audit (**94% precision**).

---

## Part 2 — Validation of the Python implementation

### 2.1 What the code contains

There are **two** code paths in `nodes.py`:

- A **refined ALF path** (the one wired live in `pipeline.py` under the `alf_workflow` tag):
  `create_graph_and_initial_sc` → `propagate_interests` → `compute_authority_scores` → `assign_topical_authorities`.
- A **legacy path**: `preprocess_followers` → `combine_user_datasets` → `extract_keyword_from_bio`
  (fashion KB + PyTextRank) → `compute_authority_score`.

The validation below focuses on the **refined path**, since that is the paper's algorithm proper.

### 2.2 Stage-by-stage verdict

| ALF stage (paper) | Code | Verdict |
|---|---|---|
| §4.1 Wikipedia vocabulary + bio entity-linking → `I(u)`, `T` | `extract_keyword_from_bio` + `construct_fashion_knowledge_base`; refined path instead reads a pre-made `raw_user_interests` CSV | ⚠️ Partial / decoupled |
| §4.2 Pass 1 `Fe` | `propagate_interests` Pass 1 | ✅ Faithful |
| §4.2 Pass 2 `Si` | `propagate_interests` Pass 2 | ✅ Faithful |
| §4.2 Pass 3 `Fi` | `propagate_interests` Pass 3 | ✅ Faithful |
| §4.2 Final `F = Fe + γ·Fi` | `F = alpha*Fe + beta*Fi` | ❌ **Deviation (HIGH)** |
| §4.3.1 `ZF` z-score of `log F` | `compute_authority_scores` (per-topic μ,σ of log) | ✅ Faithful (minor approx.) |
| §4.3.2 `wZF` weighting | `weight = log(in_degree · F)` | ✅ Mostly faithful (uses total in-degree) |
| §4.3.3 assign `argmax_t wZF`, one topic/user | `np.argmax(wzf, axis=0)` | ✅ Faithful |
| §4.3.3 FP1 popularity-bucketed percentile | single percentile + additive `tau` | ❌ **Deviation (MEDIUM)** |
| §4.3.3 FP2 voting (topics-per-user, top-k of *both*) | users-per-topic, top-k of *either* | ❌ **Deviation (HIGH)** |
| §5 recommender (Algorithm 2) | not implemented | ➖ Out of scope |
| Theorem 1 / Corollary 1 closed-form (κ, M, inverse) | not implemented | ➖ Acceptable (paper endorses Algorithm 1) |

### 2.3 The HIGH-severity findings

#### (A) Final score combination is wrong — `propagate_interests` (`nodes.py:633`)

```python
F = alpha * Fe + beta * Fi      # code
```
The paper's Algorithm 1 returns **`F = Fe + Fi`** (Corollary 2, γ=1), and the general form is **`F = Fe + γ·Fi`**
(Theorem 1). The code instead scales *both* terms by small constants (`alpha=0.1`, `beta=0.01`) and **never uses
`gamma` at all**, even though `conf/base/parameters_data_processing.yml` documents `gamma: 1.0  # F = Fe + Fi`.
So the code contradicts its own config and the paper.

Why it matters: the downstream `ZF` normalisation is per-topic on `log F`. A *uniform* positive scale of the whole
`F` matrix would cancel in the z-score — but `alpha ≠ beta` scales `Fe` and `Fi` *differently*, changing the
**explainable-vs-broader mix**, which is exactly the knob (`γ`) the paper exposes. The result is a different
authority ordering than the paper specifies, and `γ` (the documented explainability control) is dead code. The
`α`/`β` parameters belong to Theorem 1's closed form, not to the 3-pass `F` combination; importing them here is
the root of the bug.

**Fix:** `F = Fe + gamma * Fi` (and drop `alpha`/`beta` from this function, or implement Theorem 1 properly if
they are wanted). Note the *legacy* `compute_authority_score` actually uses `F = Fe + Fi` — ironically more
faithful on this point.

#### (B) FP2 celebrity-voting is inverted — `assign_topical_authorities` (`nodes.py:801-817`)

The paper: for assignment `(x,t)`, look across **user x's topics** and retain iff `t` is in the top-k of **both**
x's `F` ranking **and** x's `ZF` ranking ("if the celebrity is assigned a niche topic, we expect that topic to
*not* appear in the top-k of her F score"; `k=5`).

The code computes **top-k users per topic** (`np.argsort(F[topic_idx, :])`) and keeps the user if she is a top-k
user under `F` **or** `ZF`:

```python
top_k_f_indices  = np.argsort(topic_f_scores)[-k_top:]   # users for THIS topic
top_k_zf_indices = np.argsort(topic_zf_scores)[-k_top:]
if user_idx in top_k_f_indices or user_idx in top_k_zf_indices:   # OR, wrong axis
```

Two errors: (1) **wrong axis** — it ranks users within a topic instead of topics within a user; (2) **OR instead
of AND**, which *weakens* rather than tightens the filter. `k_top` defaults to 10 vs the paper's 5. Net effect:
the celebrity filter does roughly the opposite of its intent.

**Fix:** for each assigned `(user, t)`, rank that user's *topics* by `F` and by `ZF`; keep iff `t ∈ topk_F(user) ∧ t ∈ topk_ZF(user)`; default `k=5`.

### 2.4 The MEDIUM-severity findings

#### (C) FP1 thresholding scheme replaced — `assign_topical_authorities` (`nodes.py:789-799`)

```python
mid_idx = int(len(sorted_scores) * rho_mid)            # rho_mid = 0.5
theta_t = sorted_scores[mid_idx] + tau                 # tau = 0.1, ADDITIVE
```
The paper sets `θ_t` at a **percentile that depends on the topic's popularity bucket** (`ρ_pop, ρ_mid, ρ_tail`
with `τρ_pop = ρ_mid = ρ_tail/τ`, `ρ_mid = 60`, `τ = 1.5`). The code uses a single 50th-percentile cut plus an
additive `tau` buffer, with no popularity buckets. Defaults also differ (`ρ_mid` 0.5 vs 60; `τ` 0.1 vs 1.5 with a
different role). Consequence: popular vs tail topics are filtered identically, the very failure mode FP1 was
designed to avoid.

#### (D) Topic vocabulary is not Wikipedia-grounded, and is decoupled from the live path

- `construct_fashion_knowledge_base` builds a **fashion-only** `InMemoryLookupKB`, not general Wikipedia categories;
  there is no expert whitelist of Wikipedia categories and no canonicalisation/merging of topic variants.
- The bio→interest extraction (`extract_keyword_from_bio`) feeds the **legacy** `compute_authority_score`, while the
  **refined** ALF path reads interests from a separate `raw_user_interests` CSV (`create_graph_and_initial_sc`).
  So the paper's §4.1 (extract interests from bios) and §4.2 (propagate them) are **not connected** in the live
  pipeline — interests must be supplied externally.

### 2.5 LOW-severity notes
- `ZF` sets zero-`F` users to a flat `-3.0` ("3σ below") instead of fitting the full log-normal sufficient
  statistics over `|V|` (Eq. in §4.3.1). Pragmatic, slightly off the paper.
- `wZF` weights by **total** in-degree (`graph.in_degree`) rather than the topical follower count `n^in` of Eq.8.
  Reasonable approximation, but not identical.

### 2.6 What the tests actually guarantee
`test_alf_workflow.py` asserts matrix **shapes**, **non-negativity**, that known authorities get positive scores,
and that *different* `alpha/beta` produce *different* outputs (line ~215). It does **not** pin the paper's
`F = Fe + γ·Fi`, the FP1 percentile scheme, or the FP2 voting semantics — so findings (A)–(C) pass the suite
despite diverging from the paper. Tests encode the *current* behaviour, not the paper's.

### 2.7 Summary
The **propagation core (Passes 1–3)** is implemented faithfully and efficiently — the hard part is correct.
The **score-combination** and **false-positive** steps diverge from the paper, two of them materially. None of
the deviations are caught by the tests. Recommended priority: fix (A) `F = Fe + γ·Fi`, then (B) FP2 voting, then
(C) FP1 buckets; wire §4.1 bio-extraction into the live path and ground topics to Wikipedia (D).

---

## Part 3 — Applicability to Siftly's X/Twitter data

### 3.1 What Siftly actually collects

Siftly (`tool-siftly/`, a Next.js + Prisma/SQLite app) imports the **bookmarks (and likes) of a single X account**
— here, `x.com/manboubird`. The export `x-bookmarks-20260329_0911.json` holds **8,463 bookmarked tweets**. The
Prisma `Bookmark` model and AI pipeline give us, per tweet:

- `authorHandle`, `authorName`, `text`, `media`, `tweetCreatedAt`, `source` (`bookmark`|`like`)
- AI enrichment: `semanticTags` (tags), `entities` (`hashtags[], urls[], mentions[], tools[], tweetType`),
  `categories` (AI, with `confidence`), `enrichmentMeta` (`sentiment, people[], companies[]`).

**Two structural facts dominate the analysis:**
1. **There is no follower graph.** Siftly has neither *who follows whom* nor *followers' biographies*. It has one
   ego user and the authors that user bookmarked. (It also has no X "Lists"/following sync — `grep` over
   `lib/twitter-api.ts`, `lib/x-sync.ts` finds no list/follow/following collection.)
2. **In this particular export, author identity is missing** — all 8,463 records have `handle = "@unknown"`.
   The schema and `lib/twitter-api.ts` (`UserLegacy`) *support* author handle/name, so this is a fixable export
   gap, not a model limitation.

### 3.2 The fundamental mismatch

ALF's engine is **Hypothesis 1**: *an authority on `t` has a disproportionately high fraction of followers
interested in `t`.* That requires a **population of followers**, each with **inferable interests**, attached to
each **candidate authority**.

| ALF requires | Siftly provides | Gap |
|---|---|---|
| Follower graph `G=(V,E)`, `u→v` | Ego → bookmarked-author engagement, **one** account | No population graph |
| Followers' self-reported bios → `I(u)` | No bios; AI tags describe the **tweet**, not a follower | Interests are content-level, not follower-level |
| Many followers per authority | Exactly **one** follower (the ego) | `n=1` → Hypothesis 1 unestimable |
| Wikipedia-grounded topics | AI `categories`, `entities`, `tools[]` | Mappable (entity-linking infra already exists) |

**Honest verdict:** Applied to a *single* user's bookmarks, ALF **degenerates** — population-level authority
inference is impossible from `n=1`. The per-topic z-score and log-normal assumptions (Observation 2) need
thousands of users/edges to hold. So ALF is **not directly applicable** to one account's bookmark dump.

That said, there are three concrete, useful adaptations.

### 3.3 Path 1 — Multi-user community Siftly (the right fit) ✅

If Siftly aggregates bookmarks from **many** accounts (a community deployment, or many imported exports), build a
**bipartite engagement graph** that is directly analogous to the follower graph:

```
edge (u → v)  ⇔  bookmarker u bookmarked a tweet authored by v      (weight = count)
```

A bookmark is arguably a **stronger** topical-authority signal than a follow (more intentional). The
interest-bearing "followers" are the bookmarkers, and **their interests come from the AI topics of what they
bookmark** — exactly the role bios play in ALF. ALF then surfaces authors who are bookmarked by a *topically
concentrated* audience as topical authorities. This is a faithful, well-motivated mapping.

**Siftly → ALF data mapping**

| ALF symbol | Siftly source |
|---|---|
| candidate authority node `v` | `Bookmark.authorHandle` / `authorName` |
| interest-bearing node `u` | the bookmarking account (multi-user: each importer) |
| edge `u→v` | "u bookmarked a tweet by v" (weight = bookmark count) |
| interests `I(u)` | union of AI `categories` + `entities` + `semanticTags` over u's bookmarks, Wikipedia/Wikidata-grounded |
| topic set `T` | union of those grounded topics; whitelist via Wikipedia categories |
| clamp `Sc[t,u]=1` | topic `t` appears in u's bookmark interest set |
| `n^in_v` | number of distinct bookmarkers of `v` (or bookmark count) |

### 3.4 Path 2 — Single-user ego ranking (what's possible *today*) ◐

With one account you can't do population authority discovery, but you **can** build a *personalised* author
ranking — closer to the paper's recommender (§5, "enthusiasm") than to ALF proper:

1. Group bookmarks by `authorHandle` (after fixing the `@unknown` export).
2. For each author, aggregate the AI `categories`/`entities` of the tweets you bookmarked → an author topic profile.
3. Rank authors per topic by **volume × topical concentration** → *"my go-to authorities on topic t."*

This answers "who, in *my* bubble, is authoritative on t" — a recommender/curation feature, not global authority.

### 3.5 Path 3 — Use Siftly's AI enrichment as ALF's Wikipedia-grounded interest layer 🔌

Independent of which graph you build, Siftly's `semanticTags` / `entities.tools[]` / `categories` /
`enrichmentMeta.people[]` are an excellent substrate for ALF's §4.1. Ground them to Wikipedia/Wikidata using the
**entity-linking infrastructure already in `nodes.py`** (spaCy `InMemoryLookupKB`, currently fashion-only —
generalise it). This simultaneously fixes implementation finding (D) and supplies `T`/`I(·)` for Siftly.

### 3.6 A concrete Kedro pipeline sketch (multi-user case)

1. **Ingest** — parse the Siftly export JSON / SQLite → DataFrame `(bookmarker_id, author_handle, tweet_id, text, ai_categories, entities)`.
2. **Build engagement graph** — emit `raw_follower_data (follower_id = bookmarker, followed_id = author)` and
   `raw_user_interests (user_id = bookmarker, topic, score)` derived from grounded AI categories; feed the existing
   `create_graph_and_initial_sc`.
3. **Run ALF** — `propagate_interests` (**after fixing finding (A)**) → `compute_authority_scores` →
   `assign_topical_authorities` (**after fixing (B)/(C)**).
4. **Output** — per-topic ranked author authority list.

The refined ALF nodes are reusable **as-is** for this once findings (A)–(C) are addressed; only the ingest/graph-
construction nodes are new.

### 3.7 Validity threats specific to Siftly

- **Selection bias / bubble.** A single user's bookmarks surface authorities *relative to that user's taste*, not
  globally. Population claims need many, diverse users.
- **Missing author identity.** The current export is all `@unknown`; the X sync must capture `authorHandle`
  (the API layer supports it) before any author-level analysis is meaningful.
- **Bookmark ≠ follow.** Stronger topical signal but sparser; sparsity can break the log-normal `ZF` normalisation
  at small scale.
- **`n=1` statistics.** Z-scoring across users is undefined for one user; you need ≥ thousands of edges for the
  ALF statistics to be stable.
- **Cold-start coverage.** Bookmarks only reveal authors already engaged; ALF's real value (discovering *new*
  authorities via propagation) needs the broader graph that bookmarks alone don't provide.

### 3.8 Recommendation

- **Best fit:** deploy ALF on a **multi-user bookmark-engagement graph** (Path 1), using Siftly's AI enrichment as
  the Wikipedia-grounded interest layer (Path 3). This is a faithful and arguably stronger instantiation of the
  ALF hypothesis (intentional bookmarks vs passive follows).
- **Today, single-user:** ship Path 2 (personalised author ranking) — valuable as curation, but label it a
  *recommender*, not *authority discovery*.
- **Prerequisites:** (i) fix the `@unknown` author export; (ii) fix implementation findings (A), (B), (C);
  (iii) generalise the fashion KB to a Wikipedia/Wikidata entity linker.

---

## Appendix — Key file references

| Concern | Location |
|---|---|
| Interest propagation (Algorithm 1) | `src/topical_authority_discovery/pipelines/data_processing/nodes.py:538` (`propagate_interests`) |
| Final-score bug `F = alpha*Fe + beta*Fi` | `nodes.py:633` |
| ZF / wZF scoring | `nodes.py:644` (`compute_authority_scores`) |
| FP1 / FP2 false-positive removal | `nodes.py:720` (`assign_topical_authorities`), FP1 `:789`, FP2 `:801` |
| Graph + `Sc` construction | `nodes.py:477` (`create_graph_and_initial_sc`) |
| Bio keyword/entity extraction (legacy) | `nodes.py:312` (`extract_keyword_from_bio`), `:182` (fashion KB) |
| Live pipeline wiring | `.../data_processing/pipeline.py` (`alf_workflow` tag) |
| Default ALF parameters | `conf/base/parameters_data_processing.yml` |
| Siftly data model | `tool-siftly/prisma/schema.prisma` (`Bookmark`, `Category`, `MediaItem`) |
| Siftly export sample | `tool-siftly/x-bookmarks-20260329_0911.json` (8,463 bookmarks) |
