const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const http = require('node:http');
const path = require('node:path');
const vm = require('node:vm');
const express = require('../dashboard/node_modules/express');

const html = fs.readFileSync(path.join(__dirname, '../dashboard/public/index.html'), 'utf8').replace(/\r\n/g, '\n');
const ID = 'al-20261229101500-abc123';

test('alert routes check their input, refuse other websites and pass answers on', async () => {
  const seen = [];
  const engine = http.createServer((req, res) => {
    let raw = '';
    req.on('data', c => { raw += c; });
    req.on('end', () => {
      seen.push([req.method, req.url, raw && JSON.parse(raw)]);
      if (req.url.endsWith('/picture')) { res.writeHead(200, { 'Content-Type': 'image/jpeg' }); return res.end('JPG'); }
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ success: true, data: [] }));
    });
  });
  await new Promise(done => engine.listen(0, '127.0.0.1', done));
  const old = process.env.PYTHON_ENGINE_PORT;
  process.env.PYTHON_ENGINE_PORT = String(engine.address().port);
  const app = express();
  const events = [];
  app.set('io', { emit: name => events.push(name) });
  app.use(express.json());
  app.use('/api/alerts', require('../dashboard/src/routes/alerts'));
  const server = await new Promise(done => { const s = app.listen(0, '127.0.0.1', () => done(s)); });
  const base = `http://127.0.0.1:${server.address().port}/api/alerts`;
  const call = (method, url, body, headers = {}) => fetch(base + url, { method, headers: { 'Content-Type': 'application/json', ...headers },
    body: body && JSON.stringify(body) });
  try {
    assert.equal((await call('PUT', '/sensitivity', { weapon: 'low' })).status, 200);
    assert.deepEqual(events, ['modules_changed']);
    assert.equal((await call('POST', `/feedback/${ID}`, { wrong: true, ignore_spot: true })).status, 200);
    assert.equal((await call('POST', '/feedback/..%2Fhealth', {})).status, 400);
    assert.equal((await call('POST', '/normal-footage/cam_a/start', { minutes: 5 })).status, 200);
    assert.equal((await call('POST', '/normal-footage/cam_a/explode', {})).status, 404);
    assert.equal((await call('DELETE', '/feedback', undefined, { Origin: 'http://evil.example' })).status, 403);
    const picture = await call('GET', `/feedback/${ID}/picture`);
    assert.equal(picture.headers.get('content-type'), 'image/jpeg');
    assert.equal(await picture.text(), 'JPG');
    assert.deepEqual(seen, [['PUT', '/sensitivity', { weapon: 'low' }],
      ['POST', `/alert-feedback/${ID}`, { wrong: true, ignore_spot: true }],
      ['POST', '/normal-footage/cam_a/start', { minutes: 5 }], ['GET', `/alert-feedback/${ID}/picture`, '']]);
  } finally {
    server.close(); engine.close(); engine.closeAllConnections();
    if (old === undefined) delete process.env.PYTHON_ENGINE_PORT; else process.env.PYTHON_ENGINE_PORT = old;
  }
});

function pick(name) {
  const start = html.indexOf(`function ${name}(`);
  assert.ok(start > 0, name);
  return html.slice(start, html.indexOf('\n}\n', start) + 3);
}

test('the training form warns about too few normal pictures and keeps hard hats safe', () => {
  const { normalPlan } = vm.runInNewContext(`${pick('normalPlan')};({normalPlan})`);
  const normal = { footage: 200, wrong_alerts: { gun: 3, smoke: 2, violence: 4 } };
  const hats = normalPlan({ type: 'detection', classes: ['helmet', 'no_helmet'], images: 500, background_images: 0 }, normal);
  assert.deepEqual([hats.few, hats.fewWith, hats.safe, hats.wrong], [true, false, false, 0]);
  const guns = normalPlan({ classes: ['Pistol', 'rifle', 'knife'], images: 100, background_images: 40, normal_is_safe: true }, normal);
  assert.deepEqual([guns.few, guns.safe, guns.wrong], [false, true, 3]);
  const fights = normalPlan({ type: 'violence', classes: ['violent'], clips: 10 }, normal);
  assert.deepEqual([fights.wrong, fights.footage, fights.few], [4, 0, false]);
  assert.equal(normalPlan(null, normal), null);
});

test('the report says how many false alerts to expect', () => {
  const { trialText } = vm.runInNewContext(`${pick('trialText')};({trialText})`);
  assert.match(trialText({ trial: { minutes: 3.3, false_alerts: 1, false_alerts_low: 0 }, false_alert_limit: true }), /1 false alert<.*0 at Low/);
  assert.match(trialText({ trial: null, false_alert_limit: false }), /No trial run.*too few normal pictures/s);
  assert.equal(trialText({}), ''); // trainings from before this change
});
