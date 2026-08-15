# 2. Every model call that feeds a decision returns a schema

**Status:** Accepted · **Date:** 2026-08-14

## Context

The original system parsed prose at every boundary. The most consequential case:
a resume was summarised into a free-text paragraph, and that paragraph was
concatenated onto every retrieval query.

That had three compounding effects:

1. The query embedding was dominated by generic recruiter language
   ("results-driven", "cross-functional", "proven track record") rather than by
   the candidate's actual skills.
2. Nothing in the profile could be used as a metadata filter, because there were
   no fields — only a paragraph.
3. Nothing about the model's output could be validated, because there was no
   contract to validate against.

The answer path had the same problem in a more dangerous form: the model
produced prose that mentioned companies and roles, and no component could tell
whether those companies existed in the retrieved set.

## Decision

Every model call whose output feeds a decision returns a Pydantic schema,
generated through `llm/structured_output.generate_structured()` and validated
before it reaches business logic:

| Call | Schema | What the structure buys |
|---|---|---|
| Resume extraction | `ResumeProfile` | A skill list to build queries from; a normalised seniority to filter and score on |
| Query understanding | `SearchIntent` | Filters the application applies deterministically |
| Answer generation | `GroundedAnswer` | A `job_id` per recommendation, which makes hallucination a set-membership test |
| Cover letter | `CoverLetterDraft` | An enumerated claim list that is verified against the profile |
| Offline judge | `AnswerJudgement` | Comparable numeric scores |

The only free-text path left is `career_chat`, which deliberately grounds in
nothing and is forbidden from naming specific postings.

## Alternatives considered

**Prompt for JSON and parse leniently.** This is what the fallback layer does
when a provider lacks native structured output. As the primary mechanism it is
strictly worse: the model can and does emit conforming-looking JSON with a
misspelled field, and lenient parsing hides that.

**Function calling as a structured-output mechanism.** Works, but conflates
"call this tool" with "return this shape", and provider support for combining
tool calling with strict schemas is uneven.

## Consequences

**Good.** `GroundedAnswer.recommendations[].job_id` is what makes
`security/policies.check_citation_grounding` possible — hallucination detection
becomes a set operation rather than a judgement call. The resume profile made
metadata filtering possible at all.

**Bad.** A schema violation is a hard failure where prose would have degraded
silently. Mitigated by one bounded repair round trip, and by degrading to a
useful fallback (listing retrieved postings) rather than failing the request.

**Cost.** Strict schemas add tokens to every request — the schema is part of the
payload. Measured at roughly 150–400 extra input tokens per call, which at
gpt-4o-mini pricing is well under a hundredth of a cent.
