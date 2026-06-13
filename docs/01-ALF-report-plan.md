# Plan — Report on the ALF Topical-Authority Framework, its Python Implementation, and Siftly Applicability

This document records the **specific steps** taken (and the method/evidence behind each) to produce the
companion report [`02-ALF-framework-implementation-and-siftly-applicability.md`](./02-ALF-framework-implementation-and-siftly-applicability.md).

## Objective

1. Explain how the **Authority Learning Framework (ALF)** from
   *Discovery of Topical Authorities in Instagram* (WWW 2016, Pal et al.) is designed.
2. **Validate** whether the current Python implementation in `src/topical_authority_discovery/` faithfully
   implements the algorithm as described in the paper, stage by stage, flagging deviations and their severity.
3. **Propose** how (and whether) ALF is applicable to the X/Twitter account data collected by **Siftly**
   (`tool-siftly/`), with a concrete data mapping, a pipeline sketch, and validity caveats.

## Inputs / sources of evidence

| Source | Used for |
|--------|----------|
| `docs/www16-Discovery-of-Topical-Authorities-in-Instagram.pdf` | Ground-truth algorithm (read via the `document-skills:pdf` skill → pdfplumber text extraction) |
| `src/topical_authority_discovery/pipelines/data_processing/nodes.py` | Implementation under validation |
| `.../data_processing/pipeline.py` | How nodes are wired (which path is "live") |
| `conf/base/parameters_data_processing.yml`, `conf/base/catalog.yml` | Default ALF parameters and dataset bindings |
| `src/tests/pipelines/data_processing/test_alf_workflow.py` | What behaviour the tests actually pin down |
| `tool-siftly/prisma/schema.prisma`, `lib/*.ts`, `README.md` | Siftly data model & collection capability |
| `tool-siftly/x-bookmarks-20260329_0911.json` | Real export shape (8,463 bookmarks from one X account) |

## Steps taken

1. **Extract the paper.** Invoke `document-skills:pdf`; render text with `pdfplumber` (poppler-free) since
   `Read`'s PDF rendering needs poppler. Read all 11 pages end-to-end, including the appendix proofs.
2. **Reconstruct the framework.** Distill the design choices (§3) and the four algorithmic stages
   (§4.1 vocabulary/interests, §4.2 propagation/Algorithm 1, §4.3 scoring + false-positive removal),
   plus the recommender (§5). Capture the key equations: objective Eq.3, Theorem 1, Algorithm 1,
   ZF Eq.6, wZF Eq.8, FP1 percentile buckets Eq.9, FP2 voting.
3. **Map code → paper, stage by stage.** For each ALF stage, locate the corresponding function in
   `nodes.py`, compare line-by-line against the paper's equations, and classify each as
   *faithful / approximation / deviation*.
4. **Cross-check with config and tests.** Confirm which code path the Kedro pipeline actually runs,
   read the default `alg_params`, and check whether the tests constrain the contested formulas
   (they assert shapes/signs only, not the paper's exact `F` combination).
5. **Severity-rank the findings** (HIGH/MEDIUM/LOW) by how much each deviation changes the output ranking.
6. **Characterise Siftly's data.** Read the Prisma schema, the sync/parse libs, and the real JSON export;
   establish what entities exist (bookmarks, authors, AI tags/categories/entities) and — critically — what
   ALF needs but Siftly lacks (a population-scale follower graph; follower biographies).
7. **Decide applicability honestly,** then design adaptation paths (multi-user bipartite engagement graph;
   single-user ego ranking; AI enrichment as the Wikipedia-grounded interest layer), with a Siftly→ALF
   data-mapping table, a Kedro pipeline sketch, and explicit validity threats.
8. **Write the report** to `docs/` in Markdown.

## Deliverables

- This plan: `docs/01-ALF-report-plan.md`
- The report: `docs/02-ALF-framework-implementation-and-siftly-applicability.md`

## Out of scope

- Modifying `nodes.py` (the report recommends fixes but does not apply them).
- Running the full Kedro pipeline end-to-end (no follower/interest CSVs are present; BigQuery creds are placeholders).
- Re-deriving the appendix proofs; they are summarised, not reproven.
