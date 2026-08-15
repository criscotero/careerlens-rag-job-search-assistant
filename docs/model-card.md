# Model card

Not a card for a trained model — this system trains nothing. It describes the
composed system: what it does, where it fails, and who it could harm.

## Overview

**CareerLens** matches a candidate profile against an indexed corpus of job
postings and explains the fit, with every recommendation verified against what
was actually retrieved.

| | |
|---|---|
| Version | 1.0.0 |
| Type | Retrieval-augmented generation over a fixed corpus |
| Models used | gpt-4o-mini (request path), gpt-4o (offline judge), all-MiniLM-L6-v2 (embeddings, local) |
| Training | None. No fine-tuning, no gradient updates |
| Corpus | ~8,000 scraped job postings, mid-2021 to early-2022, US-centric, software and data roles |

## Intended use

**In scope:** exploring an indexed job corpus, understanding how a profile maps
onto available roles, drafting a first-pass cover letter, career questions that
need no postings.

**Out of scope, explicitly:**

* **Hiring or screening decisions.** This ranks jobs for a candidate. It must not
  be inverted to rank candidates for a job — it has no fairness evaluation, no
  adverse-impact analysis, and no basis for that use.
* **Authoritative career advice.** It surfaces and explains; it does not know the
  user's circumstances.
* **A live job board.** The corpus is a static snapshot from 2021–2022. Every
  posting in it is closed.
* **Legal, immigration, or compensation advice.**

## How it works

```
resume → ResumeProfile (schema)
message → SearchIntent (schema)
        ↓
hybrid retrieval (dense + BM25 → RRF → consolidate → relevance floor)
        ↓
deterministic skill-overlap analysis
        ↓
GroundedAnswer (schema, with job_id per recommendation)
        ↓
citation grounding check ── fail → answer withheld
        ↓
answer + verified citations
```

## Performance

Retrieval, on the committed sample corpus and 38-query golden set (34 scored):

| Metric | Value |
|---|---|
| Precision@1 | 0.853 |
| Precision@5 | 0.647 |
| nDCG@5 | 0.717 |
| MRR | 0.902 |
| Hit rate@5 | 0.941 |
| Distinct postings/query | 9.7 / 10 |
| Latency p95 | 147 ms |

Answer quality: the deterministic guardrail measures **0.0% ungrounded
citations**, which is model-independent. Against the deterministic fake provider
the harness runs all 12 answer cases to completion for a **75.0% (9/12)**
deterministic pass rate; the three failures are things a provider that cannot
reason structurally cannot pass. Answer-quality and judge scores against a real
provider were **not measured** — this audit ran without provider credentials and
made no paid call, and inventing numbers would defeat the purpose of having a
harness. `make eval-answers` and `make eval-answers-judge` run them.

See [evaluation.md](evaluation.md) for methodology and its known biases.

## Limitations

**Corpus.** Static, 2021–2022, US-centric, heavily weighted to software and data
roles. Roughly 30 of 400 sample postings are site-reliability roles and about 90
are data-science variants; there is one nursing posting and no trades. Searches
outside that distribution will find little, which the system says rather than
padding.

**Retrieval.** Local 384-dimensional embeddings are weaker than a hosted
embedding model. Deliberate: it keeps evaluation free, offline, and reproducible.

**Grounding.** Catches *fabricated postings*. Does not catch a fabricated
*detail* about a real posting — an invented salary attached to a genuinely
retrieved job passes the deterministic check, because every citation is real and
the invention is one level down. The offline judge is shown the posting text
precisely so it can see that class of error, but the judge needs a real provider
and has not been run against one here. Treat fabricated detail as **unmeasured**,
not as absent.

**Answer-length bias in evaluation.** Where LLM-as-judge is used, judges favour
longer and more confident answers independently of correctness.

**Agent path costs one extra model call** to reach the same verification the
workflow path gets for free. See ADR 0006.

**Single language.** English only, in prompts, corpus and skill normalisation.

## Risks and mitigations

| Risk | Mitigation | Residual |
|---|---|---|
| Recommending a job that does not exist | Citation grounding, enforced in code | Fabricated *details* about real postings |
| Cover letter claiming experience the candidate lacks | Claims enumerated and checked against the profile | Lenient matching catches wholesale fabrication, not subtle exaggeration |
| Overstating fit, leading to wasted applications | Prompt requires naming gaps; deterministic skill overlap supplied as ground truth | Model may still be encouraging |
| Prompt injection via a posting | Sanitisation, trust-boundary prompts, no side-effecting tools, grounding | Injection can degrade one answer |
| Resume data exposure | Not persisted, not logged, redacted, deletable | Text reaches the provider |
| Distributional bias in the corpus | Documented; the system states when it has little to offer | Under-represented fields get poor results |

## Fairness

**Not evaluated, and that is a real gap.** This system ranks jobs for a person.
A fairness evaluation would require demographic attributes the corpus does not
contain and that the system deliberately does not collect.

Two properties reduce the surface. Ranking is computed from text similarity and
explicit filters, not from any demographic signal. And the skill-overlap
analysis shown to the model is a deterministic set operation, not a model
judgement about a person.

That is not a fairness guarantee. It is a reason the "out of scope" list above
excludes candidate screening: the direction of use where bias would cause real
harm is the direction that has not been evaluated.

## Environmental cost

Embeddings run on CPU locally; indexing the sample corpus takes ~55 s. No
training. Inference cost is two API calls per turn. This is a small system and
its footprint is dominated by the provider's inference, not by anything here.

## Contact

Portfolio project. Issues and questions via the repository.
