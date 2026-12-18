# Configuration reference (`feeds.yaml`)

Every setting the pipeline reads. Defaults are the values used when a key is absent; the values
in `feeds.yaml` are what a normal run uses. Paths are resolved relative to the `feeds.yaml` file.

## `run` — models, storage, window

| key | type | default | what it does |
|---|---|---|---|
| `window_days` | int ≥ 1 | `3` | Only units published within this many days **of the newest unit** are paired in the candidates stage. Raising it lets older articles be compared with newer ones. It cannot exceed `ingest.max_age_days`, because older articles are never stored (validated at load). |
| `embed_model` | str | `Qwen/Qwen3-Embedding-0.6B` | Embedding model used for every similarity lane (dense body, event key, QA member check). |
| `llm_model` | str | required | Chat model for event keys, adjudication and cluster summaries. |
| `cache_dir` | path | `./cache` | `cache/robots/` (robots.txt, 24 h), `cache/pages/` (fetched article pages), `cache/llm_calls.jsonl` (call mirror). |
| `data_dir` | path | `./data` | `features.parquet`, `pairs.csv`, `clusters.json`, `run_summary.json`. |
| `db_path` | path | `./data/linker.sqlite3` | The single shared state: articles, units, event keys, LLM cache, embeddings cache, fetched pages. |
| `report_dir` | path | `./report` | `diagnostics.md`, `clusters.html`, `articles.md`, `articles.csv`. |
| `seed` | int | `13` | Seeds the RNG used for tie-breaking where order matters. |
| `max_unit_chars` | int | `6000` | A unit's text is cut to this many characters before keying and embedding (keeps prompts inside the model's context). |

### `run.llm`

| key | default | what it does |
|---|---|---|
| `provider` | `openai` | Label only; any OpenAI-compatible endpoint works. |
| `base_url` | — | Chat endpoint base (e.g. `https://api.deepinfra.com/v1/openai`). |
| `api_key_env` | `LINKER_LLM_API_KEY` | **Name** of the environment variable holding the key. Keys are never read from the file. |
| `max_concurrency` | `4` | Parallel requests for keying and adjudication. |
| `timeout_s` | `120` | Per-request timeout. |
| `max_retries` | `3` | Attempts per call before it is logged as failed. |
| `local` | `false` | Use `sentence-transformers` locally instead of the HTTP endpoint (embeddings only). |
| `price_input` | — | USD per 1M prompt tokens for the cost report. Unset = read from the provider's model list. |
| `price_output` | — | USD per 1M completion tokens. Unset = read from the provider's model list. |
| `price_cache_read` | — | USD per 1M cached tokens (reported only; the pipeline does not count cache reads). |

Cost reporting: `report/costs.md` and `data/run_summary.json` record wall time, calls, tokens,
total and average cost. Prices come from the provider (`metadata.pricing` is the list rate; its
`discount` is applied by the pipeline) and are cached for 24 h in `cache/pricing.json`. Set the
`price_*` keys to price a run at a fixed rate instead; they are charged as given, with no
discount applied on top.

There are no prompt-version settings. Prompts are fixed in code; `linker.llm.PROMPT_REVISION` is
bumped by hand when a prompt or parser changes so cached responses are not reused.

### `run.embedding`

| key | default | what it does |
|---|---|---|
| `dimension` | — | Matryoshka truncation for the embedding (Qwen3 supports it). `null` = model's full size. |
| `batch_size` | `32` | Inputs per embedding request. |
| `max_concurrency` | `4` | Parallel embedding requests. |
| `timeout_s` | `120` | Per-request timeout. |

## `ingest` — how much is read and what counts as an article

| key | default | this repo | what it does |
|---|---|---|---|
| `max_age_days` | `3` | `3` | Only feed entries published at most this many days ago are **stored**. Older entries are counted as `stale_older` and never reach segment/key/adjudicate. This is the main lever for run time and cost. |
| `min_article_words` | `200` | `200` | After fetch decision, an article whose body has fewer words is dropped (`too_short`) before it costs an LLM call. Guards against failed newsletter splits and stub pages. `0` disables the check. |
| `per_host_requests_per_second` | `1.0` | `1.0` | Politeness limit, per host, for feeds and article pages. |
| `timeout_s` | `30` | `30` | HTTP timeout for feeds and pages. |
| `user_agent` | research UA | — | Sent on every request; also used for `robots.txt` checks. |
| `robots_cache_s` | `86400` | — | How long a site's `robots.txt` is cached on disk. |
| `page_cache_s` | `604800` | — | How long a **failed** page fetch (404, non-HTML) is remembered before retrying. Successful pages are kept indefinitely. |
| `feed_read_cache_s` | `900` | — | A feed fetched less than this long ago is not requested again (`fresh_in_cache`). |

### `window_days` vs `max_age_days`

They answer different questions and operate at different stages:

- `ingest.max_age_days` decides **what exists**. It filters at ingestion, before any page is
  fetched, so an older entry is never stored, segmented, keyed or adjudicated.
- `run.window_days` decides **what may be compared**. It filters pairs in the candidates stage by
  publication time, so two stored articles further apart than this are never candidate partners.

With both at 3, everything stored is also comparable. If you raise `window_days`, articles are
compared over a longer span — but only up to what `max_age_days` kept, which is why `window_days`
above `max_age_days` is rejected at load. To analyse a longer span, raise **both**.

### Caching and expanding the window

Ingested articles are **not** re-downloaded when you widen the window, as long as the database
(`data/linker.sqlite3`) and `cache/` survive:

- Feed entries are identified by GUID and skipped if already stored (`dup_guid`).
- Article pages are cached twice: the `cache` table in the database and one JSON file per URL under
  `cache/pages/`. Raising `max_age_days` re-reads the feeds (one request each) and fetches pages
  only for entries that are new to the store.
- An article whose body came from its page (`articles.text_source = 'page'`) is never fetched again.
- Failed pages are retried after `page_cache_s`; transient errors are not cached at all.

So widening from 3 to 30 days costs one feed request per feed plus the pages of the newly included
entries — not a re-fetch of everything. `link run --refetch-pages` forces every teaser page to be
downloaded again (for example after changing extraction).

## `thresholds` — how pairs are scored, filtered and clustered

| key | default | this repo | what it does |
|---|---|---|---|
| `weights.w_full` | `0.5` | `0.5` | Weight of the min-max-normalised body-similarity term in the per-pair score `s`. |
| `weights.w_key` | `1.0` | `1.0` | Weight of the event-key similarity term. |
| `weights.w_bm25` | `0.8` | `0.8` | Weight of lexical overlap. |
| `weights.w_ent` | `0.6` | `0.6` | Weight of entity Jaccard. |
| `band_lo` | `0.35` | `0.30` | Pairs scoring below this are dropped without an LLM call. |
| `band_hi` | `0.65` | `1.01` | Pairs at or below this are adjudicated by the LLM. A value above 1 sends every plausible pair to adjudication (similarity alone never links). |
| `must_link_min` | `0.8` | `0.8` | Minimum LLM confidence for a `same_event` verdict to join two units, for `related_event` to keep them apart, and for `same_topic_different_event` to forbid joining. |
| `min_cos_full` | `0.65` | `0.65` | Content similarity a shared-outbound-link or rare-entity hard rule also needs. Raised from 0.6 after a shared NSA press release linked two unrelated stories at `cos_full=0.62`; every real shared-link pair in that corpus scored ≥0.69. |
| `key_min_cos_full` | `0.5` | `0.5` | Below this body similarity the event-key term cannot set a pair's score (key wording alone is not evidence). |
| `hard_rule_max_days` | `2` | `2` | Hard rules only apply to pairs published within this many days. |
| `rare_idf` | `3.0` | `3.0` | Entity IDF above which a shared entity counts as "rare" for the rare-entity hard rule. |
| `member_min` | `0.55` | `0.55` | A cluster member whose similarity to the cluster summary falls below this is flagged. |
| `attach` | `false` | `false` | Attach otherwise-singleton units to a cluster when their score reaches `attach_min`. |
| `attach_min` | `0.7` | `0.7` | Score needed to attach a singleton when `attach` is on. |

Tune `band_lo` from `report/diagnostics.md`: its histogram shows where unrelated pairs end and
same-event pairs begin.

## `feeds` — one entry per source

| key | default | what it does |
|---|---|---|
| `name` | required | Source label used in every output and in the store. Must be unique. |
| `url` | — | Feed URL. A feed without one is kept in config but skipped (`feed_url_missing`). This is how The Batch was disabled before it had a URL. |
| `max_entries` | all | Keep only the newest N entries of the feed (for archive feeds such as Hugging Face). Counted after the age window, newest first. |
| `min_article_words` | inherits `ingest.min_article_words` | Per-feed override of the word floor. Use for feeds whose items are legitimately short (a breach notice is ~60-110 words); `None` = the global value. |
| `newsletter` | `false` | The feed publishes a whole email per entry. Each entry is split into one entry per story at ingest (`email_split.py`) — see below. |
| `fetch_fulltext` | `true` | Fetch the article page to get real text. Only used when the feed body is shorter than `fetch_fulltext_max_words`. |
| `fetch_fulltext_max_words` | `0` | Fetch the page when the feed body is shorter than this. `0` means the default teaser threshold (150 words). |
| `skip_title_regex` | — | If the **RSS entry title** matches (case-sensitive), the entry is dropped and its page is never fetched. Use when an article's structure cannot be split reliably, or when it is a digest of one-line pointers rather than stories (MIT's `^The Download:`). |
| `link_filter_regex` | — | If set, only entries whose URL matches (case-insensitive) are kept — for category feeds. |
| `separator_regex` | — | Splits one article into several story units. Matched against the **segmentation text** (a heading line becomes `## Heading`, bold becomes `**text**`), never raw HTML — see README, "How separators are matched". Prefix `§` makes the pattern a literal marker; prefix `¶` makes the matched line *close* the previous story (a byline). |
| `comments` | — | Fetches the item's discussion thread and appends it to the body — only for items whose title matches `include_title_regex`. Configured for Hacker News with `^Ask HN:` (see below). |

### Which feed sets which key

Most sources are pure configuration: a key set in `feeds.yaml` and read at one point in shared code.
Only three sources need Python, and each of those lives in its own module rather than in the shared
stages. This table is generated from `feeds.yaml` by `tests/test_config_docs.py`, which fails when the
two disagree — so a new per-feed key has to be documented here in the same change.

| feed | keys set (beyond `name`/`url`) | why |
|---|---|---|
| Ahead of AI | `fetch_fulltext: false` | Monthly Substack essays, whole text in the feed. |
| Epoch AI | `fetch_fulltext: false`, `skip_title_regex` (`^the epoch brief`), `separator_regex` (`^#{1,2} `) | The Brief is an unsplittable digest; ordinary posts split on `<h2>` headings. |
| Hugging Face - Blog | `max_entries: 10` | The feed carries its whole archive (~900 posts). |
| Import AI | `fetch_fulltext: false`, `separator_regex` (`^\*{3,}$`) | Issues separate stories with a `***` rule. |
| Interconnects AI | `fetch_fulltext: false` | Whole text in the feed; no roundup series. |
| Latent Space | `fetch_fulltext: false` | Whole text in the feed; `[AINews]` digests are skipped by title in the older config path. |
| The Batch | `fetch_fulltext: false`, `newsletter: true` | One email per entry, split by `email_split.py` (site-specific code). |
| Ars Technica | `skip_title_regex` (`^(?:Rocket Report|Research roundup)`) | Roundups with inconsistent item structure: skipped, not mis-split. |
| MIT Technology Review | `fetch_fulltext: false`, `skip_title_regex` (`^The Download:`) | The Download is a digest of 44-word pointers, not stories. |
| News - AlternativeTo.net | `fetch_fulltext: false` | Feed carries the article; robots.txt is allowed at the apex. |
| Slashdot | `fetch_fulltext: false` | Feed carries the story text. |
| TechCrunch | — | Defaults work: teaser in the feed, article fetched from the page. |
| Hacker News | `comments`, `min_article_words: 60` | `Ask HN` threads are fetched by `threads.py` (site-specific code); self-posts are legitimately short. |
| It's FOSS | `skip_title_regex` (`Weekly #`) | Weekly digests are not split; see the note in `feeds.yaml`. |
| CyberInsider | — | Defaults work. |
| Have I Been Pwned latest breaches | `fetch_fulltext: false`, `min_article_words: 40` | Breach notices are ~60-110 words by design. |

Site-specific code, in one place each:

| module | for | what is specific to the site |
|---|---|---|
| `threads.py` | Hacker News | `kids`, `time`, `score`, `[dead]`, and the hnrss statistics footer in the feed markup. |
| `email_split.py` | The Batch | HubSpot rich-text modules and the "We're thinking:" closing paragraph. |

Everything else is site-agnostic. If a second site needs a discussion thread or a newsletter split,
that is the moment to generalise these two modules — not before.

### `comments` — discussion threads

An `Ask HN:` item is a question, and its answers are in the thread: the comments are the article.
For any other item the comments are people reacting to a page ingest already fetches, so they are
not fetched at all (`include_title_regex: '^Ask HN:'`).

A `Tell HN:` item is a self-post as well, but its comments are discussion around what the author
wrote rather than an answer, so it matches neither rule and gets no thread. Its item page extracts
to the same text (measured at 0.97–0.999 character similarity), so no separate rule is needed to
keep the fulltext stage away from it.

| key | default | what it does |
|---|---|---|
| `include_title_regex` | required | Only items whose title matches get their thread fetched. |
| `item_id_regex` | required | Regex on the item URL with one capture group for the thread id: `news\.ycombinator\.com/item\?id=(\d+)`. |
| `api_url` | required | Item endpoint; `{id}` is replaced: `https://hacker-news.firebaseio.com/v0/item/{id}.json`. |
| `max_comments` | `20` | At most this many comments are appended. |
| `max_depth` | `4` | Replies deeper than this are not followed. |
| `min_chars` | `240` | Stop collecting once the appended comments reach this many characters. |

Every fetched item is cached in the store (`hn_item:<id>`), so a re-run makes no requests. Requests
are bounded: at most `max_comments × 2` replies are loaded per parent, so a 300-reply question does
not cost 300 requests at one per second. Removed comments arrive as the literal text `[dead]`
(without a `dead` flag) and are skipped, so they take no `Comment N` number. The appended thread is
plain text (`Comment 1.1 (author, 3 points): …` with two spaces of indent per level), so a
`<p>` inside a comment cannot be read as a paragraph break. `articles.thread_id` records
which thread was appended, so running the stage again does not duplicate it, and the article's
`text_source` becomes `thread`.

hnrss ends every entry with its own statistics (`Comments URL: …`, `Points: …`, `# Comments: …`).
Those are removed at ingest: they are not part of the post, and on a self-post they were the only
links in the body. `Article URL:` is kept, because on a link post it is the only feed text, and
the fulltext stage replaces it with the page.

### `newsletter: true`

For feeds that put an entire email in one Atom entry (Kill the Newsletter). The whole email has no
reliable separator — its "News" heading, sponsor blocks and job ads look like section marks — so a
separator regex cannot work. Instead, ingest splits each email into one entry per story using the
newsletter's own structure: a story is a rich-text block whose headline is followed by the labelled
sections and ends with the authors' "We're thinking:" paragraph. Section labels and promo emails are
dropped. Each story gets a stable id (`<email-id>:story-N`), its own URL
(`<email-page>/story-N.html` — a path segment, because `canonical_url` drops fragments and
fragment-only links would deduplicate to one article), the email's publish date, and the story's
own headline and HTML. Set `separator_regex: null` for such a feed.
