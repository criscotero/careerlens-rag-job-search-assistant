# Data

## The corpus

A scraped export of ~8,000 LinkedIn job postings, mostly software and data
roles, dated mid-2021 to early-2022. 18 columns; the five that matter are
`title`, `company`, `description`, `location`, `post_url`.

**The full 76 MB export is not committed.** It is a downloaded artefact, not
source, and committing it made the repository 27 MB of git objects and every
clone slow. It lives in `data/raw/` and is git-ignored.

**A 400-posting stratified sample is committed** at `data/samples/jobs_sample.csv`
(1.5 MB), so a clean checkout can build an index, run the retrieval evaluation,
and serve real answers with one command. An evaluation harness nobody can run is
decoration.

```bash
make sample   # regenerate from data/raw/jobs.csv
make index    # build the index from whichever corpus is configured
```

Sampling is stratified by job function and seniority and seeded, so it is
reproducible and covers the query space the golden set exercises rather than
being 400 copies of whatever sorts first.

## Known data-quality issues

Found during ingestion, and worth knowing because they shape the code:

**Descriptions are doubly HTML-escaped.** The raw field contains `&lt;br&gt;`,
not `<br>`. The original pipeline embedded that verbatim, so markup tokens
consumed a large share of the embedding model's 256-word-piece input budget and
the generator was shown text like `&lt;li&gt;5 years Python&lt;/li&gt;`.
`retrieval/cleaning.py` unescapes repeatedly (with a round cap) and strips tags,
preserving block structure as newlines.

**Seniority labels are unreliable and often absent.** 28% of postings are
"Not Applicable" or blank. `normalise_seniority` falls back to the title when
the label is missing, which recovered about a third of those. Explicit labels
still win, even when they look wrong — the corpus contains a posting titled
"Lead Data Science Engineer" labelled "Internship", a genuine upstream error.
Overriding labels with titles would fix that one case and corrupt the many where
the title is the weaker signal ("Data Scientist II" tells you nothing).

**"Mid-Senior level" is the most common value** (113 of 400 in the sample) and
maps to `senior`, not `mid`. Matching it as `mid` would mislabel a quarter of
the index.

**No work-mode column.** Remote/hybrid/on-site is inferred from the location
field, falling back to the *opening* of the description — scanning the whole
body matches boilerplate like "remote possibility discussed at offer stage".
Only `remote` is reliable enough to filter on.

**Duplicates.** The same posting is listed by multiple staffing agencies.
Ingestion de-duplicates on a content fingerprint of title + company + the first
600 characters of the description; 6 of 400 sample rows were duplicates.

**Short descriptions are scraping failures.** "Apply on our website." Postings
whose cleaned description is under 280 characters, or whose token diversity is
below 25%, are rejected as boilerplate.

**Salary is almost always missing.** Which is why the answer prompt explicitly
forbids inventing salary figures.

## Ingestion report

`make index` prints the rejection breakdown:

```
Ingested 394 of 400 rows (1.5% rejected)
  - duplicate_content                 6

Indexed 1,707 chunks from 394 postings (4.3 chunks/posting) in 55.0s
```

Rejections are counted by reason rather than silently dropped. A sudden change
in that ratio is the earliest signal that the upstream export changed shape.

## Identifiers

`job_id` comes from the export's own `post_id` where present, otherwise a hash
of title + company + URL. **Not the row number**, which the original
implementation used — that shifted every posting's identity whenever a row was
added upstream, silently invalidating every stored citation.

Chunk ids are `{job_id}::{ordinal}`, deterministic, which is what makes
re-ingestion an upsert rather than an append.

## Provenance and licensing

The corpus is third-party scraped content used here for portfolio and evaluation
purposes. It is not redistributed in full — only the 400-posting sample, with
descriptions truncated to 6,000 characters. Postings are public listings; no
personal data about applicants is present.

Job-posting text is treated as **untrusted third-party input** throughout; see
[security.md](security.md).
