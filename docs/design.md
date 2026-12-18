# Design notes

Why the pipeline is built this way, and what was measured along the way. Read
[`config.md`](config.md) for what each setting does; this file explains the reasoning behind the
choices that are not obvious from the code.

## Clustering, not similarity thresholds

The obvious approach — embed every article, group those above a cosine threshold — was abandoned
after looking at real pairs. Cosine similarity measured "same subject", not "same event":

- Firefox's post-quantum rollout and Chrome's P-256 certificate cutoff scored `cos_full = 0.57`
  and were linked, although they are different events reported by different vendors.
- Two unrelated Latent Space and Slashdot stories reached `s = 0.735` on event-key wording alone
  while their bodies shared almost nothing (`cos_full = 0.354`).

Both failures are invisible in aggregate (they look like a good recall number) and only appear
when you read the clusters. Hence the structure:

1. a **score** decides how much attention a pair deserves,
2. an **LLM** decides whether the pair is the same event when the score is ambiguous,
3. **constrained clustering** applies those verdicts, with `same_event` as a must-link and
   `related_event` / `same_topic_different_event` as cannot-links.

The last point matters: `related_event` means "same story, distinct happening" (a Senate hearing
and the later SEC filing about it). Treating it as a non-match keeps the two clusters separate but
linked in the report; treating it as a match collapses the whole story into one wrong cluster.

## Hard rules need content evidence

The plan specified a hard rule for "both link to the same URL". On real feeds that chained
unrelated articles: newsletters and section pages link to the same few sources on every item, so
one shared link joined eighteen different stories.

Every hard rule now also requires `cos_full >= min_cos_full`, and shared-link rules apply only to
cross-source pairs (the goal is cross-source confirmation; a newsletter's own blocks share
boilerplate with each other). The gate is `0.65`, raised from 0.6 after two unrelated security
stories were linked by a shared NSA press release at `cos_full = 0.62`.

## The event-key term cannot stand alone

A pair's score is `max` over weighted signals. That let the event-key term alone decide a pair:
two headlines on one broad topic ("leaderboard", "crypto") can share key wording while their
bodies share nothing. When `cos_full < key_min_cos_full` (0.5) and the key term is the highest, the
pair is scored on content, lexical overlap and entities only. Rows suppressed this way are marked
`key_only_suppressed` in `features.parquet`.

## Separators are matched against a text layer, not HTML

Feeds are extracted to plain text before storage, so a separator regex cannot see `<h2>` or
`<strong>`. Raw HTML cannot be matched either, because the page is already converted. A middle
layer is stored (`articles.seg_text`): one paragraph per line, headings written as `## Heading`,
bold as `**text**`. A separator regex matches that, which keeps the patterns readable and stable
across feeds.

A separator is also only a boundary when it is a *marker*, never a prefix of prose — otherwise
`The Download: …` becomes a story boundary. See `boundary.py` for the four forms (`***`, a heading,
a whole-line bold label, a trailing byline) and `¶` / `§` prefixes for the special cases.

**Testing this against real text mattered more than designing it.** The Batch's feed ships an
entire email as one Atom entry, so it is split at ingest (`email_split.py`) rather than by a
separator: its "News" heading, sponsor blocks and job ads all look like section marks. The rule is
the newsletter's own — a story is the block whose headline is followed by the labelled sections and
*ends* with the authors' "We're thinking:" paragraph.

## Everything is cached, by content

Every LLM call is cached on `sha256(stage + revision + model + input)`, and embeddings and fetched
pages are cached too. A second run over unchanged data makes no network calls and finishes in
seconds, which is what makes it practical to iterate on the scoring and clustering without paying
for tokens.

Fetched pages are cached twice: in the SQLite store (authoritative) and as files under
`cache/pages/`, so the network is skipped before the database is touched. A successful page is
reused indefinitely; a 404 is retried after `page_cache_s`; transient errors are never cached.

## Scratching the metadata is part of the design

Several bugs here were silent: a wrong answer that still produced plausible-looking output. They
are the reason the reports are as verbose as they are.

- **Cluster confidence** was computed from a feature map keyed in stored pair order but looked up
  in sorted order, so about half of all pairs scored 0 and collapsed to a floor of 0.35. The
  Chrome pair (`s = 1.0`) and a weak digest merge (`s = 0.32`) looked identical until the key was
  made canonical.
- **Skipping an article did not remove its units.** `articles()` excluded provisional rows but
  `units()` did not, so an article skipped by a later title rule kept appearing in results.
- **The teaser threshold was capping article length.** Every article from a feed with a separator
  was clipped to 150 words, which then failed the word minimum and was dropped — three feeds were
  silently contributing nothing.
- **Newsletter story links were fragment-only** (`page.html#story-2`). URL canonicalisation drops
  fragments, so all four stories of an issue deduplicated to one.

Each of these now has a regression test. The general lesson: a pipeline stage that reports a count
(normalised to zero, deduplicated away, clipped) produces a confident wrong answer, so the
diagnostics report the counts and the article listing shows what actually reached analysis.

## Deliberate deviations from the original plan

| planned | built | why |
|---|---|---|
| shared-link hard rule on any pair | cross-source + `cos_full` gate | one link chained 18 unrelated stories |
| rare-entity hard rule alone | plus `cos_full` gate | rare entities merged different stories naming the same prominent name |
| any regex match is a boundary | marker-only boundaries | sentence prefixes became boundaries |
| separators match normalised text | separators match a segmentation text layer | structure was invisible after extraction |
| blockquote separator for Import AI | `***` lines | the planned `^\s*"?\s*>` never occurs in that feed |
| three candidate lanes | four (adds event-key embedding) | title+lede is dominated by newsletter house style |
| similarity above `band_hi` links | above `band_hi` adjudicates | high similarity means same subject as often as same event |

## Not evaluated

There are no labels and no accuracy metric. Band edges and weights were set by inspecting the
score distribution, so treating them as tuned would be wrong. The honest position is that the
pipeline finds real cross-source events (the Nvidia hearing, the Chrome change, the DoorDash
breach) and also produces clusters that a human would reject; the reports exist to tell those
apart.
