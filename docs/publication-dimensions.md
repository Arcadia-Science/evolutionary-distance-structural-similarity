# Publication figure generation

All retained static and interactive figures use the shared palette in `scripts/arcadia_plot_style.py`, backed by `arcadia-pycolor` 0.6.5. Interactive HTML/CSS/JavaScript colors are filled from the same palette when generated. Parchment, Lapis, Chateau and Tangerine retain explicit hex values from the supplied 2026 style guide, which differ from that package version. Custom intermediate gradient shades are retained. Atkinson Hyperlegible fonts and figure layouts are configured locally rather than using the package's default theme.

The current publication has 13 figure entries, with 13 static views and three interactive views. These simulation figures use a 1,000-point-wide Full_wide artboard (1,000 pixels at 72 DPI). The three interactive figures each keep one fixed aspect ratio and scale to fit their iframe (see below); the four-panel empirical recovery figure uses 1,000-pixel Full_wide at a height of 950 pixels. Layouts are reflowed at their assigned widths. The guide also defines a 490-pixel Half_square size. Heights normally range from 500 to 1,180 pixels. Figure 9 uses a 1,180-pixel height and a three-row, two-column layout for two example families, labeled A and B.

Static figures are exported at **72 DPI**: a 1,000-pixel PNG corresponds to a 1,000-point SVG/PDF artboard. SVG width and height use explicit `pt` units, and their viewBox coordinates match those dimensions one-to-one. PNG files retain their actual artboard pixel dimensions, rather than being exported at double resolution. Publication validation checks that SVG/PDF point dimensions match PNG pixel dimensions at 72 DPI and that the static figures remain below 1,200 pixels tall. Browser previews retain their designed display widths; these previews scale the vector artwork and do not define its native point sizes.

Numeric labels are exported at **14.5 pt**. This includes numeric axis ticks, colorbar values and standalone numeric annotations. Descriptive labels remain body text even when they contain numbers (for example, “TM-score 0.7”). Body and axis text use 15 pt, panel letters use 38 pt, and legend titles use 17 pt. Layouts reserve room for these sizes rather than reducing type to fit.

Text uses Atkinson Hyperlegible Next, with standalone numeric labels in Atkinson Hyperlegible Mono. The bundled Next font lacks β, so static mathematical β labels use DejaVu Sans for that glyph only. PDFs embed their font subsets and standalone interactive HTML embeds the Atkinson fonts; editable SVG text requires those fonts on the viewing system.

Numbers are **14.5 pt at the native SVG/PDF artboard size**. Matplotlib writes `font-size: 14.5px` inside SVGs, where a local coordinate unit now maps directly to one point through the explicit canvas dimensions. We preserve these dimensions instead of rewriting them in CSS pixels. At 72 DPI the PNG text is also 14.5 pixels tall in nominal font size. Open the vector artwork at its native dimensions in Illustrator: resizing the whole figure also scales its text. A browser uses 96 CSS pixels per inch, so a preview constrained to 1,000 CSS pixels is smaller than a native 1,000-point artboard. The validation checks native numeric point sizes in the static SVGs; it does not claim to validate Illustrator import behavior.

## Rebuild and validate

From the repository root, with the saved results available:

```sh
MPLCONFIGDIR=/tmp/tze-mpl python scripts/reproduce_publication.py --stage figures
python scripts/reproduce_publication.py --stage interactive
python scripts/reproduce_publication.py --stage export
python scripts/validate_publication.py
```

Run the sizing pass after individual plot generators, which retain their working
canvas sizes. `--only MODULE ...` rebuilds selected generators. The temporary save
hook affects only current publication figures and writes their final sizes directly
to `reports/publication-assets/figures/`. The local report reads these same files. It never changes the shared library's save behavior.
`reports/figure-dimensions.json` records dimensions, content bounds and text-layout
diagnostics. Matplotlib tick labels outside axis limits are excluded from clipping
checks because they are not drawn; annotation checks measure text, not leader lines.

The figures stage also redraws the PPK1 static and interactive figures from saved curves and summaries (`scripts/ppk1_empirical_sampling.py --figures-only`), without repeating sampling or fitting.

## Embed the interactive figures

Use the standalone HTML files in `reports/publication-assets/figures/`. They embed
all fonts and data and need no access to the parent page. Preserve the existing panel
labels: A left/right and B left/right match the edited manuscript.

Each figure has **one fixed aspect ratio**. Set the publisher's iframe to that ratio:

| HTML | Aspect ratio (width:height) | Height at 1,000 px wide |
| --- | --- | --- |
| `INTERACTIVEHEAT.html` | 60:36 | 600 px |
| `EMPIRICALCURVES.html` | 60:32.5 | 542 px |
| `BETAHEATMAPS.html` | 60:49 | 817 px |

In frames at least 720 px wide, a figure fills its frame exactly at its ratio, with no
empty space or scrolling: `scripts/figure_templates/fixed-aspect.css` ties 1 rem to the frame
size (never below 12 px) and every length is in `rem`, `%` or `fr` (16 SVG units = 1 rem).
In narrower frames, or when the reader zooms in, text stays at 16 px, controls are 44 px
tall, panels stack, and the frame scrolls.

Example for the recovery comparison; substitute the hosted HTML URL:

```html
<iframe
  src="INTERACTIVEHEAT.html"
  title="Explore recovery heatmaps and fitted structural curves"
  style="display:block;width:100%;aspect-ratio:60/36;border:0"
  sandbox="allow-scripts"
  loading="lazy"></iframe>
```

If the publisher uses a sandbox, JavaScript must be allowed. No `allow-same-origin`
permission is needed. Give each iframe a distinct descriptive title ([iframe
reference](https://developer.mozilla.org/en-US/docs/Web/HTML/Reference/Elements/iframe)).

Controls use native buttons, selects and sliders; Tab enters and leaves the
frame, and visible focus is retained during interactions. Heatmap cells support
arrow keys and Enter/Space. Selection changes are announced. Concise chart
descriptions expose the selected recovery counts, observed ranges, and PPK1
curve support and endpoints to screen readers ([W3C complex-image guidance](https://www.w3.org/WAI/tutorials/images/complex/)).

Browser regression checks embed each figure at its declared ratio in sandboxed iframes
320, 390, 650, 720, 845 and 1,000 px wide. At 720 px and wider, the figure must fill the
frame without scrolling, with no element past its edge and no overlapping plot labels. In
narrower frames and at 200% zoom, text (including plot labels) must be at least 12 px,
controls at least 44 px, and everything reachable by scrolling. The checks also cover
resizing without lost state or focus, keyboard navigation, chart descriptions,
accessibility-tree exposure, and axe checks. Run them using Chrome and
temporary test dependencies:

```sh
npm install --prefix /tmp/tze-iframe-check playwright-core@1.65.1 @axe-core/playwright@4.14.0
NODE_PATH=/tmp/tze-iframe-check/node_modules node tests/browser_interactive_figures.cjs
```

Set `CHROME_PATH` if Chrome is not in its usual location. Screenshots and layout
measurements go to `/tmp/tze-iframe-results` (override with `FIGURE_TEST_OUTPUT`).
These checks do not replace a VoiceOver/NVDA check in the publisher's final embed.

## Colour conventions

The figure palette and exact colour overrides are defined in
[`scripts/arcadia_plot_style.py`](../scripts/arcadia_plot_style.py).

| Meaning | Colour |
| --- | --- |
| Initial-rate recovery | Aster `#7A77AB` |
| Whole-curve recovery | Lime `#97CD78` |
| Failed fits / neutral curves | Bark `#8F8885` |
| Background | Parchment `#FEF7F1` |
| Positive / negative predictor recovery difference | Lapis `#2B66A2` / Cinnabar `#9E3F41` |
| PPK1 all pairs / within-group pairs | Aegean `#5088C5` / Amber `#F28360` |
| PPK1 support intensity | White `#FFFFFF` to Charcoal `#484B50` |

Beta −1.9, −1.5, −0.75, 0, 2 and 10 use `#F7B846`, `#FFB883`, `#F28360`,
`#C85152`, `#9E3F41` and `#52180A`, respectively. Recovery difference scales span
−100 to +100 percentage points. Colours identify recovery or comparison categories;
significance is indicated separately by circles where applicable.
