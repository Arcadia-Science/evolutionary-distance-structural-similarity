// Run with temporary playwright-core and @axe-core/playwright dependencies; see docs/publication-dimensions.md.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const http = require('node:http');
const path = require('node:path');
const { chromium } = require('playwright-core');
const AxeBuilder = require('@axe-core/playwright').default;
const root = path.resolve(__dirname, '..');
const allFigures = ['INTERACTIVEHEAT', 'EMPIRICALCURVES', 'BETAHEATMAPS'];
const figures = process.argv.length > 2 ? process.argv.slice(2) : allFigures;
assert.ok(figures.every(name => allFigures.includes(name)), 'Unknown figure name');
const output = process.env.FIGURE_TEST_OUTPUT || '/tmp/tze-iframe-results';
fs.mkdirSync(output, { recursive: true });

// In-page check: no element outside the figure, no clipped text, no overlapping SVG labels.
const layoutAudit = () => {
  const figure = document.querySelector('.figure'), box = figure.getBoundingClientRect();
  const pad = parseFloat(getComputedStyle(figure).paddingTop), scroller = document.scrollingElement;
  const inner = { l: box.left + pad - 1, r: box.right - pad + 1, t: box.top + pad - 1, b: box.bottom - pad + 1 };
  const name = e => `${e.id ? '#' + e.id : e.tagName.toLowerCase()} "${(e.textContent || '').trim().slice(0, 40)}"`;
  const problems = [];
  for (const e of figure.querySelectorAll('*')) {
    if (e.closest('.sr-only, defs') || ['title', 'desc', 'option'].includes(e.tagName)) continue;
    if (e.closest('svg') && !['text', 'svg'].includes(e.tagName)) continue;  // plot shapes may be clipped
    const r = e.getBoundingClientRect();
    if ((r.width || r.height) && (r.left < inner.l || r.right > inner.r || r.top < inner.t || r.bottom > inner.b)) problems.push(`outside figure: ${name(e)}`);
    if (!e.closest('svg') && e.clientHeight && e.scrollHeight > e.clientHeight + 1) problems.push(`text taller than its box: ${name(e)}`);
  }
  for (const svg of figure.querySelectorAll('svg')) {
    const texts = [...svg.querySelectorAll('text')].map(t => [t, t.getBoundingClientRect()]).filter(([, r]) => r.width);
    for (let i = 0; i < texts.length; i++) for (let j = i + 1; j < texts.length; j++) {
      const [a, ra] = texts[i], [b, rb] = texts[j];
      if (a.contains(b) || b.contains(a)) continue;
      if (Math.min(ra.right, rb.right) - Math.max(ra.left, rb.left) > 1 && Math.min(ra.bottom, rb.bottom) - Math.max(ra.top, rb.top) > 1) problems.push(`overlapping labels: ${name(a)} / ${name(b)}`);
    }
  }
  return {
    aspect: [parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--fig-w')), parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--fig-h'))],
    frame: [innerWidth, innerHeight], figure: [box.width, box.height],
    scroll: [scroller.scrollWidth - scroller.clientWidth, scroller.scrollHeight - scroller.clientHeight],
    problems,
  };
};

// Resolves once the figure has redrawn for its current size (resize observers run before paint).
const settled = () => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));

// In-page check for narrow frames: readable text (SVG text measured as rendered), 44px controls,
// no sideways scrolling, and every control plus the end of the figure reachable by scrolling.
const readabilityAudit = () => {
  const scroller = document.scrollingElement, problems = [];
  const name = e => `${e.id ? '#' + e.id : e.tagName.toLowerCase()} "${(e.textContent || '').trim().slice(0, 30)}"`;
  let smallest = Infinity;
  for (const e of document.querySelectorAll('.figure *')) {
    if (e.closest('.sr-only, defs, [hidden]') || ['title', 'desc', 'option'].includes(e.tagName)) continue;
    if (![...e.childNodes].some(n => n.nodeType === 3 && n.textContent.trim())) continue;
    let size = parseFloat(getComputedStyle(e).fontSize);
    const svg = e.closest('svg');
    if (svg && svg.viewBox.baseVal.width) size *= svg.getBoundingClientRect().width / svg.viewBox.baseVal.width;
    smallest = Math.min(smallest, size);
    if (size < 11.9) problems.push(`text ${size.toFixed(1)}px: ${name(e)}`);
  }
  for (const control of document.querySelectorAll('.figure button, .figure select, .figure input')) {
    const r = control.getBoundingClientRect();
    if (r.width < 43.5 || r.height < 43.5) problems.push(`control ${Math.round(r.width)}x${Math.round(r.height)}px: ${name(control)}`);
    control.scrollIntoView({ block: 'nearest', inline: 'nearest' });
    const q = control.getBoundingClientRect();
    if (q.top < -1 || q.bottom > innerHeight + 1 || q.left < -1 || q.right > innerWidth + 1) problems.push(`unreachable: ${name(control)}`);
  }
  scroller.scrollTop = scroller.scrollHeight;
  if (document.querySelector('.figure').getBoundingClientRect().bottom > innerHeight + 1) problems.push('end of figure unreachable');
  scroller.scrollTop = 0;
  if (scroller.scrollWidth > scroller.clientWidth) problems.push('sideways scrolling');
  return { rootFont: parseFloat(getComputedStyle(document.documentElement).fontSize), smallest, problems };
};

(async () => {
  const server = http.createServer((request, response) => {
    const url = new URL(request.url, 'http://localhost');
    const name = url.searchParams.get('figure');
    if (!figures.includes(name)) { response.writeHead(404).end(); return; }
    response.setHeader('Content-Type', 'text/html; charset=utf-8');
    if (url.pathname === '/figure') {
      response.end(fs.readFileSync(path.join(root, 'reports/publication-assets/figures', `${name}.html`)));
    } else {
      response.end(`<!doctype html><html lang="en"><head><title>Iframe test</title></head><body style="margin:0"><a id="before" href="#after">Before figure</a><iframe title="${name}" sandbox="allow-scripts" src="/figure?figure=${name}" style="display:block;width:1000px;height:800px;border:0"></iframe><a id="after" href="#before">After figure</a></body></html>`);
    }
  });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  const origin = `http://127.0.0.1:${server.address().port}`;
  let browser;
  try {
    browser = await chromium.launch(process.env.CHROME_PATH ? { executablePath: process.env.CHROME_PATH } : { channel: 'chrome' });
    const context = await browser.newContext({ viewport: { width: 1280, height: 1100 } });
    const page = await context.newPage();
    const errors = [], measurements = [];
    page.on('pageerror', error => errors.push(error.message));
    for (const name of figures) {
      await page.goto(`${origin}/embed?figure=${name}`);
      const frame = page.frames().find(item => item.url().includes('/figure?'));
      await frame.waitForSelector(name === 'INTERACTIVEHEAT' ? '#cc-map svg' : name === 'EMPIRICALCURVES' ? '#ppk-support' : '#tr-initial svg', { state: 'attached' });
      const [figW, figH] = (await frame.evaluate(layoutAudit)).aspect;
      assert.ok(figW > 0 && figH > 0, `${name}: page must declare --fig-w and --fig-h`);
      const resize = async width => {
        const height = Math.round(width * figH / figW);
        await page.locator('iframe').evaluate((el, [w, h]) => { el.style.width = `${w}px`; el.style.height = `${h}px`; }, [width, height]);
        await frame.waitForFunction(([w, h]) => innerWidth === w && innerHeight === h, [width, height]);
        await frame.evaluate(settled);
        return height;
      };
      // 720px and wider: the figure fills its aspect-ratio frame exactly. Narrower: readable and scrolls.
      let buttonText;
      for (const width of [1000, 845, 720, 650, 390, 320]) {
        const height = await resize(width);
        const layout = await frame.evaluate(layoutAudit);
        assert.deepEqual(layout.frame, [width, height]);
        assert.deepEqual(layout.problems, [], `${name}: layout problems at ${width}px`);
        if (width >= 720) {
          assert.ok(layout.scroll[0] <= 0 && layout.scroll[1] <= 0, `${name}: scrolling at ${width}x${height}`);
          assert.ok(Math.abs(layout.figure[0] - width) <= 1 && Math.abs(layout.figure[1] - height) <= 1, `${name}: figure ${layout.figure} does not fill ${width}x${height}`);
          if (width === 845) buttonText = await frame.evaluate(() => parseFloat(getComputedStyle(document.querySelector('.figure button')).fontSize));
          console.log('Layout', name, `${width}x${height}`, 'fills frame, no scrolling, no overflow or overlaps');
        } else {
          const readable = await frame.evaluate(readabilityAudit);
          assert.equal(readable.rootFont, 16, `${name}: narrow frames use 16px text`);
          assert.deepEqual(readable.problems, [], `${name}: readability problems at ${width}px`);
          console.log('Layout', name, `${width}x${height}`, `readable (smallest text ${readable.smallest.toFixed(1)}px), 44px controls, all content reachable`);
        }
        measurements.push({ name, width, height, figure: layout.figure });
        if (width === 1000 || width === 320) await page.locator('iframe').screenshot({ path: path.join(output, `${name}-${width}.png`) });
      }
      // 200% browser zoom halves the frame's CSS width; text must get larger, not stay the same size.
      {
        const zoomed = await browser.newContext({ viewport: { width: 640, height: 900 }, deviceScaleFactor: 2 });
        const zoomPage = await zoomed.newPage();
        await zoomPage.goto(`${origin}/embed?figure=${name}`);
        await zoomPage.locator('iframe').evaluate((el, [w, h]) => { el.style.width = `${w}px`; el.style.height = `${h}px`; }, [423, Math.round(423 * figH / figW)]);
        const zoomFrame = zoomPage.frames().find(item => item.url().includes('/figure?'));
        await zoomFrame.waitForFunction(() => innerWidth === 423);
        await zoomFrame.evaluate(settled);
        const readable = await zoomFrame.evaluate(readabilityAudit);
        const zoomedText = 2 * await zoomFrame.evaluate(() => parseFloat(getComputedStyle(document.querySelector('.figure button')).fontSize));
        assert.deepEqual(readable.problems, [], `${name}: readability problems at 200% zoom`);
        assert.ok(zoomedText >= 1.5 * buttonText, `${name}: text must enlarge at 200% zoom (${buttonText}px to ${zoomedText}px)`);
        console.log('Zoom', name, `200%: button text ${buttonText.toFixed(1)}px to ${zoomedText.toFixed(1)}px, all content reachable`);
        await zoomed.close();
      }
      await resize(1000);
      await page.locator('#before').focus();
      await page.keyboard.press('Tab');
      assert.notEqual(await frame.evaluate(() => document.activeElement.tagName), 'BODY', `${name}: Tab must enter the iframe controls`);
      if (name === 'INTERACTIVEHEAT') {
        await frame.locator('#cc-panel').selectOption('true:2');
        await frame.locator('#cc-one').focus(); await page.keyboard.press('Space');
        assert.equal(await frame.locator('#curve-comparison select').count(), 1, 'Only the original recovery-panel selector remains');
        assert.equal(await frame.locator('#cc-apply').count(), 0);
        await page.keyboard.press('Tab'); await page.keyboard.press('Tab');
        assert.equal(await frame.evaluate(() => document.activeElement.id), 'cc-cell-0-15');
        for (let i = 0; i < 3; i++) await page.keyboard.press('ArrowRight');
        for (let i = 0; i < 11; i++) await page.keyboard.press('ArrowDown');
        assert.equal(await frame.evaluate(() => document.activeElement.id), 'cc-cell-3-4');
        await page.keyboard.press('Enter');
        assert.match(await frame.locator('#cc-status').innerText(), /Set 1 updated/);
        const cell = frame.locator('#cc-cell-3-4'); await cell.focus();
        await page.keyboard.press('ArrowRight');
        assert.equal(await frame.evaluate(() => document.activeElement.id), 'cc-cell-4-4');
        await page.keyboard.press('Enter');
        assert.match(await frame.locator('#cc-status').innerText(), /Set 2 updated/);
        assert.equal(await frame.evaluate(() => document.activeElement.id), 'cc-cell-4-4');
        await resize(800);
        assert.equal(await frame.evaluate(() => document.activeElement.id), 'cc-cell-4-4', 'Resize preserves keyboard focus');
        assert.match(await frame.locator('#cc-curve-one svg').getAttribute('aria-label'), /of 50 families pass/);
        const legend = frame.locator('.cc-range-label');
        assert.equal(await legend.innerText(), 'Observed min/max across all 50 families (individual ranges may be narrower)');
        assert.equal(await legend.locator('..').evaluate(el => el.children.length), 2, 'Legend has one swatch and one flowing text block');
        assert.equal(await frame.locator('#cc-map [role="button"][tabindex="0"]').count(), 1);
      } else if (name === 'EMPIRICALCURVES') {
        const slider = frame.locator('#ppk-sample-size'); await slider.focus();
        await page.keyboard.press('ArrowRight'); assert.equal(await slider.inputValue(), '20');
        await page.keyboard.press('End'); assert.equal(await slider.inputValue(), '150');
        await page.keyboard.press('Home'); assert.equal(await slider.inputValue(), '10');
        await frame.locator('#ppk-threshold-control button').nth(1).focus(); await page.keyboard.press('Enter');
        assert.equal(await frame.locator('#ppk-threshold-label').innerText(), '70%');
        assert.match(await frame.locator('#ppk-status').innerText(), /70% sequence identity/);
        const check = await frame.evaluate(() => {
          const data = JSON.parse(document.getElementById('ppk-data').textContent);
          const entry = data.samples['10']['grouped_0.7'];
          const first = entry.score.findIndex(value => value !== null);
          return { expected: entry.score[first].toFixed(3), description: document.getElementById('ppk-sampling-description').textContent };
        });
        assert.ok(check.description.includes(`similarity ${check.expected}`));
        assert.match(check.description, /Within-group pairs: supported at/);
        await resize(800);
        assert.equal(await frame.locator('#ppk-threshold-label').innerText(), '70%');
        await frame.locator('#ppk-sample-size').focus(); await page.keyboard.press('End');  // longest status text
      } else {
        await frame.locator('[data-view="difference"]').focus(); await page.keyboard.press('Space');
        assert.equal(await frame.locator('.tr-view:not([hidden])').getAttribute('id'), 'tr-difference');
        assert.equal(await frame.locator('[data-view][aria-pressed="true"]').count(), 1);
        assert.equal(await frame.locator('#topology-recovery button').count(), 3, 'Only the three recovery-view buttons remain');
        assert.match(await frame.locator('#tr-difference svg').getAttribute('aria-label'), /Each cell uses 50 families/);
      }
      assert.deepEqual((await frame.evaluate(layoutAudit)).problems, [], `${name}: layout problems after interaction`);
      // Tab can exit the iframe after operating its controls; there is no keyboard trap.
      let escaped = false;
      for (let i = 0; i < 25; i++) {
        await page.keyboard.press('Tab');
        if (await page.evaluate(() => document.activeElement.id === 'after')) { escaped = true; break; }
      }
      assert.ok(escaped, `${name}: keyboard must be able to leave iframe`);
      await page.goto(`${origin}/figure?figure=${name}`);
      assert.equal(await page.locator('details, table').count(), 0, `${name}: no read-values panels or tables`);
      const audit = await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa', 'wcag21aa', 'wcag22aa']).analyze();
      assert.deepEqual(audit.violations.map(v => ({ id: v.id, targets: v.nodes.map(n => n.target) })), [], `${name}: accessibility violations`);
      const session = await context.newCDPSession(page);
      const tree = await session.send('Accessibility.getFullAXTree');
      assert.ok(tree.nodes.some(node => node.role?.value === 'image' && (node.name?.value || '').length > 80), `${name}: descriptive chart label exposed in accessibility tree`);
      if (name === 'EMPIRICALCURVES') assert.ok(tree.nodes.some(node => (node.description?.value || '').includes('Within-group pairs:')), 'PPK1 curve summary exposed to screen readers');
      fs.writeFileSync(path.join(output, `${name}-accessibility.json`), JSON.stringify(tree, null, 2));
      console.log(`${name}: resizing, keyboard, chart descriptions, accessibility tree and axe checks passed`);
    }
    assert.deepEqual(errors, [], 'No browser errors');
    fs.writeFileSync(path.join(output, 'layout.json'), JSON.stringify(measurements, null, 2));
    console.log(JSON.stringify(measurements));
  } finally {
    if (browser) await browser.close();
    await new Promise(resolve => server.close(resolve));
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
