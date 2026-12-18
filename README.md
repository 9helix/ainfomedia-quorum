# linker — grouping news by the event it reports

News feeds cover the same event many times: five sites report the same Nvidia hearing, three
write up the same Chrome certificate change. This project turns a set of RSS feeds into
**clusters of articles that describe the same real-world event**, so a downstream agent can ask
"what happened this week, and who covered it?" and get one entry per event with its confirmations.

```
uv run link run
```

That reads the feeds, analyses them, and writes a report. Everything runs through `uv`; there is
no `pip install` step.

> **Status: phase 1.** The pipeline works end to end and is inspectable, but it is not evaluated
> against labels — there are no accuracy numbers, only diagnostics and hand-checks. Known weak
> spots are listed under [What this does and does not do yet](#what-this-does-and-does-not-do-yet).

## The idea in one paragraph

Comparing article text alone does not work: two pieces about the same hearing share much less
wording than two pieces about the same broad topic. So each article is first reduced to a
structured **event key** by an LLM — *actor did action to object* — and pairs are judged on both
their text similarity and their event keys. Pairs that look related but ambiguous are handed to
the LLM as a yes/no question; everything is then grouped with a constraint-aware clustering step
that refuses to join stories the LLM says are different.

## Requirements

CPython 3.11 and `uv`. An OpenAI-compatible chat + embeddings endpoint; the defaults use
DeepInfra with `Qwen/Qwen3-Embedding-0.6B` for embeddings and the chat model named in
`run.llm_model`. Set the key in `.env`, which is loaded automatically:

```bash
cp env.example .env && chmod 600 .env   # put LINKER_LLM_API_KEY=... in it
uv run link run
```

No key at all still runs ingest and segment; the LLM stages need one.

## What a run does, step by step

The stages live in `src/linker/pipeline.py` and run in this order. Each is one function, and each
can be re-run alone with `--only <stage>` or resumed with `--from <stage>`.

### 1. Ingest — get the articles

Fetches each feed politely (per-host rate limit, real user agent, `robots.txt` from the site's
apex host), keeps entries newer than `ingest.max_age_days`, and stores each one with its title,
URL, publish time, body text and the links inside it. Every skip is recorded with a reason
(`skip_title_regex`, `stale_older`, `robots_disallowed`, …), so a missing article is explainable
rather than mysterious.

Three feed shapes need help at this point:

- **Teaser feeds** (Ars Technica, TechCrunch, It's FOSS) ship one paragraph, so the article page is
  fetched and extracted instead — and cached, so later runs make no network calls.
- **Email newsletters** (The Batch, via Kill the Newsletter) ship a whole email as one entry. It is
  split into one entry per story using the newsletter's own structure; promos are dropped.
- **Roundups** publish many stories in one article. These are either dropped whole
  (`skip_title_regex`) or split at a reliable marker (`separator_regex`), depending on whether the
  feed's structure can be trusted.
- **Questions, not articles** — Hacker News `Ask HN:` items. The linked page is the discussion
  thread, and the comments *are* the story, so the top comments are appended to the question
  (`comments.include_title_regex`). A `Tell HN:` item is a post the author wrote in full, with the
  comments as discussion around it, so no thread is fetched. Every other Hacker News item links to
  a real article, which is fetched normally; its thread is ignored.

### 2. Segment — one article, one story

Most articles become a single **unit**. A unit is the thing the rest of the pipeline reasons
about: a title plus a body. Newsletter blocks and roundups can yield several units, so "unit" is
deliberately not the same as "article".

Anything too short to be about a distinguishable event (under `ingest.min_article_words`) is
dropped here, before it costs an LLM call.

### 3. Key — what event does this report?

One LLM call per unit turns the text into a small JSON object: the event(s) it reports
(`actor / action / object / date / outcome`), the entities it names, and any product versions.
This is the step that makes the rest possible — it converts "an article about Nvidia" into "the
Senate hearing where Huang testified".

More than one event key in one unit means the unit is a roundup: it is re-split if the feed has a
separator, otherwise it is excluded. Responses are schema-validated, retried once, then
quarantined rather than being allowed through half-formed.

The LLM output is cached by `sha256(stage + revision + model + input)`, so re-runs are free.

### 4. Candidates — which pairs are worth looking at?

Comparing every pair of units is quadratic and pointless. For each unit the pipeline collects its
likely partners within `window_days` by four independent routes:

- **dense** — nearest neighbours by embedding of the unit text,
- **key** — nearest neighbours by embedding of the event key,
- **bm25** — shared rare words,
- **outbound** — both link to the same URL (ignoring URLs that many units link to, which are
  boilerplate rather than evidence; relative hrefs are dropped, as they are site navigation).

The union of those routes becomes the candidate set. `k` is a per-unit budget, never a cap on how
large a cluster may become.

### 5. Features — describe each pair with numbers

Every candidate pair gets one row of comparable signals: cosine similarity of the texts, of the
titles, and of the event keys; lexical overlap; shared entities weighted by how rare they are;
whether the units name conflicting product versions; how far apart they were published; whether
they share a link; and whether they come from the same source. These rows are also written to
`data/features.parquet` — the hook for a learned classifier later.

The two version columns are recorded but not used: neither the score nor the rules reads them.
Across 3,780 candidate pairs a version conflict co-occurred with a high entity overlap exactly
zero times, so a "conflicting versions" rule would never have fired. They stay in the parquet so a
classifier can test them later; they do not decide anything today.

### 6. Score — decide, or ask

Two **hard rules** can settle a pair without the LLM: the same rare entity, or a shared outbound
link. Each requires real content similarity too, so a shared boilerplate link cannot chain
unrelated stories together.

Everything else gets a soft score `s` — a weighted maximum of the normalised signals — and falls
into one of three fates:

| score | action |
|---|---|
| below `band_lo` | discarded without a model call |
| inside `[band_lo, band_hi]` | **sent to the LLM to adjudicate** |
| above `band_hi` | still adjudicated; similarity alone never links |

That last row is deliberate and was learned from the data: high text similarity means "same
subject" (Firefox's post-quantum rollout vs Chrome's certificate cutoff score 0.57) far more often
than "same event".

### 7. Adjudicate — the expensive, decisive question

Only the ambiguous band is asked, one cached call per pair: *do these two report the same event?*
The answer is one of `same_event`, `same_topic_different_event`, `related_event` (same story,
different happening — a hearing and a later filing), `different` or `unclear`, with a confidence
and a sentence of reasoning citing both units.

### 8. Cluster — group without merging the wrong things

Grouping is constrained clustering, not plain k-means or linkage:

- `same_event` verdicts (above `must_link_min`) are **must-links**,
- `same_topic_different_event` and `related_event` verdicts are **cannot-links**.

Must-links are applied strongest-first with union-find; an edge that would put two cannot-linked
units in one cluster is refused and recorded. This is what keeps "the hearing" and "the SEC filing
about it" as two clusters that point at each other, instead of one lump or two unrelated cards.
Units left with no must-link stay singletons.

### 9. QA — summarise, and check the cluster against itself

One LLM call writes a one-line summary per multi-unit cluster, then each member is embedded and
compared with that summary; a member that does not fit is flagged (`low_member_similarity`). If the
LLM fails, the summary falls back to the cluster's most central member, so a cluster is never
left without one. A **confidence** combines the mean pairwise score, the adjudication confidences
and the share of members that fit the summary.

### 10. Report

| file | what it is for |
|---|---|
| `report/clusters.html` | the result to read: every cluster with members, sources, confidence and flags; amber cards show clusters linked by a *related* relationship |
| `report/articles.md` / `.csv` | every unit of the run with title, URL, body source and event key — the surface for hand-checking a questionable merge |
| `report/diagnostics.md` | stage statistics, the score histogram with the band overlaid, skipped links, per-source contribution |
| `report/costs.md` | wall time per stage, LLM calls, tokens, price, total and average cost |
| `data/features.parquet` | one row per candidate pair, the input for a future classifier |
| `data/clusters.json` | the run document: clusters, members, related links, exclusions |

## What this does and does not do yet

**The same event is sometimes found across sources.** On a week of 13 feeds the run produced
multi-source clusters for stories like the Nvidia Senate hearing, the Chrome certificate change,
the DoorDash breach and the Mozilla post-quantum rollout.

**But the separation is uneven**, and this is honest rather than tuned:

- Most units stay singletons. Some feeds simply do not overlap, and some clusters are one source
  and one story.
- There are no labels and no accuracy metric. The band edges and weights were set by inspecting the
  score distribution, not by validation.
- A cluster can be *related* rather than the same event, and a low confidence is the system telling
  you it is unsure rather than a guarantee.
- Ingestion choices (which feeds, which titles are skipped, whether a roundup is split or dropped)
  matter more to the result than any model parameter.

`report/diagnostics.md` and `report/articles.md` exist so these judgements can be checked by hand
rather than trusted.

## Where to look

| I want to… | go to |
|---|---|
| change a feed, threshold or model | [`docs/config.md`](docs/config.md) — every setting, with defaults |
| understand why a pair was linked | `report/diagnostics.md`, then the pair's row in `data/features.parquet` |
| check whether a non-match is really two events | `report/articles.md` |
| see the cost of a run | `report/costs.md` |
| read the design rationale | [`docs/design.md`](docs/design.md) |
| run one stage, inspect, or debug | `uv run link --help`, `uv run link inspect --help` |

## Layout

```
src/linker/
  pipeline.py     stage order and orchestration (start here)
  ingest.py       feeds, robots, page fetching
  email_split.py  one email entry -> one entry per story (The Batch; site-specific)
  threads.py      discussion threads appended to a body (Hacker News; site-specific)
  segment.py      article -> units; boundary.py decides what a separator really splits
  keys.py         unit -> event key (LLM)
  candidates.py   which pairs to consider
  score.py        pair features, hard rules, soft score, adjudication prompt
  cluster.py      constrained clustering
  qa.py           cluster summaries and member checks
  report.py       diagnostics, HTML, article listing
  store.py        the SQLite state everything shares
tests/            unit tests for the rules that are easy to get wrong
docs/             config reference and design notes
```

## Tests

```bash
uv run pytest -q
uv run ruff check .
```

The tests concentrate on the rules that fail quietly: separator boundaries, newsletter splitting,
URL canonicalisation and deduplication, the scoring gates and the clustering constraints.
