# Predicting March Madness (Public App)

## Static site for GitHub Pages

The root `index.html` is a standalone multi-page site, separate from the
Streamlit app. Pages are switched with URL hashes and share one set of
prediction files in `predictions/2026/`:

- `#/bracket` — interactive bracket builder (`frontend/static_bracket.js`).
  Opens on a full-bracket view; clicking a region zooms in to make picks, and
  `Esc` returns to the full bracket. Picks are saved in the visitor's browser.
- `#/odds` — advancement odds table (`frontend/advancement_odds.js`) with
  search, region/seed/minimum-percentage filters, sortable columns, and
  championship, region and upset-spotlight panels.
- `#/matchup` — game-by-game explorer (`frontend/game_explorer.js`): pick any
  two teams for win probabilities, confidence, each team's odds, a
  distribution against the whole field, and model drivers. Teams are kept in
  the link (`#/matchup?a=<slug>&b=<slug>`) so a matchup can be shared.
- `#/upsets` — upset finder (`frontend/upset_finder.js`): Round of 64 upsets
  ranked by model edge (model probability minus the seed pairing's historical
  win rate), with a model-vs-history scatter, top-15 bars and a sortable
  table. It reads `historical_r64_seed_rates.json`, a small aggregate of
  seed-pairing win counts.
- `#/optimizer` — bracket optimizer (`frontend/bracket_optimizer.js`): browse
  the precomputed top 25, filter them by champion diversity, inspect all 63
  picks, or run a new candidate search against the 5,000 precomputed tournament
  outcomes. Live searches accept 50–2,000 candidates and run entirely in the
  browser.
- `#/deepdive` — team deep dive (`frontend/team_deep_dive.js`): a team's
  advancement odds and Round of 64 matchup, its high and low statistical
  outliers versus the field (z-scores and percentiles computed in the browser
  from `team_stats.json`), a per-metric histogram, and a five-axis profile.
  The team is kept in the link (`#/deepdive?team=<slug>`).
- `#/portfolio` — upset portfolio builder (`frontend/upset_portfolio.js`):
  selects a set of Round of 64 upsets that maximizes the expected upset
  hit-rate, with sliders for number of upsets, minimum seed gap, minimum
  underdog win probability, and a per-region cap. Shows the selected portfolio
  and the candidate pool.
- `#/historical-trends` — historical tournament trends
  (`frontend/historical_trends.js`): seed-vs-seed win rates, upset rates by
  round and year, champion seed/quadrant distribution, and Round of 64 win % by
  seed. Reads the small public aggregates `historical_seed_results_agg.json`,
  `historical_upsets_agg.json`, and `historical_champions_agg.json`; filters by
  year range, rounds, and minimum games per cell. Charts are drawn inline as
  SVG (no chart library).

`frontend/site.js` holds the shared pieces (year, cached data loading, team
names, routing). To add a page, add a `page-<name>` section and nav link in
`index.html`, add `<name>` to `PAGES` in `site.js`, and put the page logic in
its own script.

To preview it, serve this directory over HTTP (for example, run
`python -m http.server 8000` here and open `http://localhost:8000/`).
Opening the HTML file directly may block loading the JSON files.

To publish, enable GitHub Pages for this public repository and select the root
of the publishing branch. For another year, update `YEAR` in
`frontend/site.js` and generate that year's files from the private repo with
`python Scripts/export_static_site_data.py --year <year>`. It writes the
prediction JSON files to `predictions/<year>/` and compacts the matchup
explanations (about 1 MB instead of about 9 MB).

Everything in the public repository and GitHub Pages site is downloadable.
Only publish reviewed bracket fields and prediction outputs here; never copy
training datasets, other years' raw team data, model artifacts or credentials
into it. The one deliberate exception is `predictions/<year>/team_stats.json`:
the numeric per-team stats for that single tournament year (no schedules and no
other years), which the Team Deep Dive page needs. Delete that file and the
page's data load to stop publishing it.
The existing Streamlit app is unchanged.

## Existing Streamlit app

This repository also contains the existing Streamlit app code.

- Live app (add after deploy): `<STREAMLIT_APP_URL>`

### Private data access

Training datasets and model artifacts are kept in a **private GitHub repo** to
avoid making them publicly downloadable. Unlike the static bracket, the
Streamlit app fetches its required private files **server-side** at runtime
using a read-only GitHub token stored in Streamlit Secrets.

## Deployment (Streamlit Community Cloud)

1) Push this repo to GitHub as **public**.
2) Create a new app on Streamlit Community Cloud pointing at this repo.
3) In the Streamlit app settings, add Secrets:

```toml
[private_data]
repo = "CodyButtles/Predicting-March-Madness"
ref = "main"
token = "<YOUR_FINE_GRAINED_READ_ONLY_TOKEN>"
```

Token guidance:
- Use a **fine-grained** GitHub token
- Limit access to only the private repo `CodyButtles/Predicting-March-Madness`
- Grant **read-only** access to repository contents

## Notes

- The app is pinned to a single year (2024) for public deployment.
- If you run this repo locally without the private data repo + token, pages that require data will fail with missing-file errors.

 
