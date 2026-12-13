# Predicting March Madness (Public App)

## Static bracket for GitHub Pages

The root `index.html` is a standalone bracket builder, separate from the
Streamlit app. It uses the 2026 bracket field, advancement probabilities and
matchup predictions in `predictions/2026/`. Picks are saved in the visitor's browser.
It opens on a full-bracket view; clicking a region zooms in to make picks, and
`Esc` returns to the full bracket.

To preview it, serve this directory over HTTP (for example, run
`python -m http.server 8000` here and open `http://localhost:8000/`).
Opening the HTML file directly may block loading the JSON files.

To publish, enable GitHub Pages for this public repository and select the root
of the publishing branch. For another year, update the `YEAR` constant in
`frontend/static_bracket.js` and add that year's three prediction JSON files
under `predictions/<year>/`.

Everything in the public repository and GitHub Pages site is downloadable.
Only publish reviewed bracket fields and prediction outputs here; never copy
training datasets, raw team data, model artifacts or credentials into it.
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
