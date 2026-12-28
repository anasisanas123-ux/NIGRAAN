const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

// The switches above the cameras on the Live page.
function setup(list, reply) {
  const elements = new Map();
  const element = () => ({ innerHTML: '', textContent: '', classList: { contains: () => false, toggle() {} } });
  const calls = [];
  const html = fs.readFileSync(path.join(__dirname, '../dashboard/public/index.html'), 'utf8').replace(/\r\n/g, '\n');
  const start = html.indexOf('// Live tab: one switch each'), end = html.indexOf('// ---- Unknown people:');
  assert.ok(start > 0 && end > start);
  const context = vm.createContext({
    document: { getElementById(id) { if (!elements.has(id)) elements.set(id, element()); return elements.get(id); } },
    escHtml: String, ENGINE_OFF: 'engine off', modulesRetry: null, applied: null,
    clearTimeout() {}, setTimeout(fn, ms) { calls.push(['retry', ms]); return 1; },
    async api(url, options) { calls.push([options?.method || 'GET', { ...options?.body }]); return reply(); },
  });
  vm.runInContext(html.slice(start, end) + '\nfunction applyModules(l){ applied=l; renderQuickModules(l); }', context);
  if (list) context.renderQuickModules(list);
  return { context, calls, el: id => context.document.getElementById(id) };
}
const LIST = [
  { key: 'weapon', label: 'Weapon', enabled: true }, { key: 'violence', label: 'Violence', enabled: false },
  { key: 'gait', label: 'Gait', enabled: true }, { key: 'custom_detectors', label: 'Custom', enabled: false },
  { key: 'custom:fire', label: 'Fire', enabled: true, parent: 'custom_detectors' },
];
const box = (html, key) => html.match(new RegExp(`<input[^>]*data-key="${key}"[^>]*>`))?.[0];

test('shows guns, violence and trained detectors with their real state', () => {
  const html = setup(LIST).el('quick-modules').innerHTML;
  assert.match(box(html, 'weapon'), / checked /);
  assert.doesNotMatch(box(html, 'violence'), / checked /);
  assert.doesNotMatch(box(html, 'custom:fire'), / checked /); // its main switch is off, so it is not running
  assert.equal(box(html, 'gait'), undefined);
});

test('switching a trained detector on also turns on its main switch, off leaves it alone', async () => {
  const h = setup(LIST, () => LIST);
  await h.context.setModule({ checked: true, dataset: { key: 'custom:fire', parent: 'custom_detectors' } }, 'quick-status');
  await h.context.setModule({ checked: false, dataset: { key: 'custom:fire', parent: 'custom_detectors' } }, 'quick-status');
  assert.deepEqual(h.calls, [['PUT', { 'custom:fire': true, custom_detectors: true }], ['PUT', { 'custom:fire': false }]]);
  assert.equal(h.el('quick-status').textContent, 'Saved.');
});

test('a failed change goes back to its old position and a stopped engine is retried', async () => {
  const h = setup(LIST, () => { throw new Error('not reachable'); });
  const input = { checked: false, dataset: { key: 'weapon' } };
  await h.context.setModule(input, 'quick-status');
  assert.equal(input.checked, true);
  assert.equal(input.disabled, false);
  assert.equal(h.el('quick-status').textContent, 'not reachable');
  assert.equal(await h.context.loadModules(), null);
  assert.equal(h.el('quick-status').textContent, 'engine off');
  assert.equal(h.el('quick-modules').innerHTML, '');
  assert.deepEqual(h.calls.at(-1), ['retry', 8000]);
});
