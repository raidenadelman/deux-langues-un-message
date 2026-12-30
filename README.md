# Deux langues, un message?

When a bilingual Canadian MP speaks French instead of English in the House of Commons, does what they say change?

**Short answer:** in some ways, yes. In the 44th Parliament, the same MP speaking French mentions Quebec more (+8.6 percentage points), mentions "Canadians" less (−6.2) and attacks rivals less (−6.1). Whether they talk more about provinces is inconclusive.
These are associations, not proof of cause.

![Differences between French and English for the four predictions](outputs/results_44th.png)

The pattern isn't limited to MPs from Quebec: MPs from elsewhere show it too (exploratory, run after the main results).

I fixed four hypotheses, the word lists, the model and the decision rules in advance (26 December 2026), then tested them once on held-out data: two supported, one inconclusive, one wrong. **Read the [write-up](WRITEUP.md).**
The pre-registration and the dated working history are in a private repository. Commit IDs in `outputs/` refer to it.

## Rebuild the data
`data/processed/paragraphs.parquet` (about 740 MB) and the raw XML (about 1.4 GB) are too big for GitHub. To recreate them:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m src.fetch       # official Hansard XML; about an hour, skips files already present
.venv/bin/python -m src.build       # parse, align, link speakers; about 3 minutes
.venv/bin/python -m src.describe    # tables and charts in outputs/
.venv/bin/python -m src.langcheck   # automated checks of the language flag
.venv/bin/python -m src.validation score   # word lists vs AI labels
.venv/bin/python -m src.validation human   # my human check of "attack"
.venv/bin/python -m src.power       # detectable effects, with language labels shuffled
.venv/bin/python -m src.models      # pre-registered models, development sample only
.venv/bin/python -m src.chart_results   # results chart, from the saved holdout results
.venv/bin/python -m src.explore     # exploratory: Quebec vs other MPs, and examples (44th)
.venv/bin/python -m pytest -q
```

The holdout run (`.venv/bin/python -m src.models holdout`) refuses to start while `outputs/models_holdout.csv` exists. To reproduce it, commit the removal of that file in a separate copy of the repo.

The current Parliament is still sitting, so a later download will contain more sittings than the 1,171 used here
(42nd Parliament to 26 November 2026). `data/processed/sitting_log.csv` lists the sittings used and their row counts.

## Known limitations
- **I have not checked the language flag against video.** It passed automated checks only: [outputs/language_checks.txt](outputs/language_checks.txt).
- **The word lists were AI-identified and scored on AI-labelled paragraphs**, so the scores in [outputs/validation_scores.csv](outputs/validation_scores.csv) are not a fully independent test. Attacks take the most judgment, so I labelled 50 short paragraphs for them without seeing the AI's answers. My labels matched on all 50 ([scores](outputs/human_check.txt)). I haven't checked the provinces labels. Quebec and Canadians are close to simple word searches.
- Hansard is edited, not strictly verbatim. MPs choose when to use each language, so any difference is an association, not proof of cause.
