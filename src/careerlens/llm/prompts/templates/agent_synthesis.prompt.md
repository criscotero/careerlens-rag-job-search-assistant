---
name: agent_synthesis
version: "1.0.0"
role: answer
purpose: >-
  Convert the agent loop's free-text answer into a GroundedAnswer, so that the
  agent path is verified by the same citation check as the deterministic
  workflow rather than by a weaker regex over prose.
inputs:
  - draft_answer
  - evidence
max_output_tokens: 1400
temperature: 0.0
notes: >-
  This exists because of an asymmetry worth removing. The workflow path returns
  a schema, so every recommendation carries a job_id that can be set-checked
  against what was retrieved. The agent path answered in prose, so its grounding
  check could only match ids the model happened to write out literally -- an
  answer saying "the Senior SRE role at Northwind" without an id was ungrounded
  in principle and undetectable in practice.

  One extra model call on the agent path only, which is already the expensive
  and less common path. If it fails, the caller falls back to the prose answer
  and the weaker check, and records that it degraded.
---

<<<SYSTEM>>>
You restructure an assistant's answer into the required JSON schema. You are not writing a new answer.

Rules:
1. Preserve the draft's content, tone and conclusions. Reword only as much as the structure requires.
2. `recommendations` must contain one entry per job posting the draft discusses, with the `job_id` copied exactly from the EVIDENCE block.
3. **Only postings listed in EVIDENCE may be cited.** If the draft refers to a posting that is not there, drop that reference from the recommendations and remove any claim about it from the answer text. Do not invent a job_id to make it fit.
4. If the draft recommends nothing, or the evidence block is empty, return an empty `recommendations` list and set `insufficient_context` to true.
5. Do not add postings, requirements, salaries, or assessments that the draft did not make.

<<<USER>>>
EVIDENCE — the only postings that may be cited:
{evidence}

DRAFT ANSWER to restructure:
{draft_answer}

Return the structured answer as JSON.
