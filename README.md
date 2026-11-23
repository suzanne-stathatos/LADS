# LADS project page

Source of the LADS project page. This branch (`website`) holds only the site, as in the SAVeD repository.
When GitHub Pages is switched on for this branch (Settings → Pages → Deploy from a branch → `website`, `/`),
the page is served at https://suzanne-stathatos.github.io/LADS/.

The page is plain HTML, CSS and JavaScript with no build step. To look at it locally:

```bash
python3 -m http.server 8000      # then open http://localhost:8000
```

## Layout

| Path | What it is |
|---|---|
| `index.html` | All text and markup |
| `static/css/site.css` | Styles |
| `static/js/site.js` | The reading route, the videos and the interactive figures |
| `static/data/lads-data.js` | The numbers behind every figure, exported from the paper's figure data |
| `static/media/` | Sonar videos and space-time images |
| `static/figures/` | Favicon and the link-preview image |

## Before the page goes public

Search `index.html` for these and fill them in:

- `id="authors"` and `id="affiliations"`: the author line. Each author is `<a href="...">Name</a>`.
- `id="link-paper"`, `id="link-data"`, `id="card-data"`, `id="card-paper"`: replace each "soon" placeholder with a link
  once the arXiv number and the Caltech DATA record exist.
- `id="bibtex"`: authors and arXiv number.

## Figures

Every interactive figure reads `static/data/lads-data.js`. The file is generated from the same data tables as the
paper's figures, so the page and the paper cannot drift apart silently. Regenerate it after a number in the paper
changes. Chart colours were checked for colour-vision deficiency. Marker shape, direct labels and a table view carry
the same information where two colours are close.
