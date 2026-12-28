const test = require('node:test');
const assert = require('node:assert/strict');
const http = require('node:http');
const express = require('../dashboard/node_modules/express');
const Unknown = require('../dashboard/src/models/Unknown');
const Detection = require('../dashboard/src/models/Detection');
const engine = require('../dashboard/src/utils/pythonEngine');

async function serve(t, routes) {
  const app = express();
  app.use(express.json());
  app.use('/', routes);
  const server = http.createServer(app).listen(0, '127.0.0.1');
  await new Promise(resolve => server.once('listening', resolve));
  t.after(() => server.close());
  return `http://127.0.0.1:${server.address().port}`;
}

test('deleting unknown people clears the engine first, then the database', async t => {
  const calls = [];
  t.mock.method(engine, 'request', async (method, path) => { calls.push(`${method} ${path}`); return {}; });
  t.mock.method(Unknown, 'deleteMany', async query => { calls.push(['people', query]); return { deletedCount: 1 }; });
  t.mock.method(Detection, 'deleteMany', async query => { calls.push(['log', query]); return { deletedCount: 3 }; });
  const url = await serve(t, require('../dashboard/src/routes/unknowns'));
  assert.equal((await fetch(`${url}/UNK-004`, { method: 'DELETE' })).status, 200);
  assert.deepEqual(calls, ['DELETE /unknowns/UNK-004', ['people', { global_id: 'UNK-004' }], ['log', { global_person_id: 'UNK-004' }]]);
  calls.length = 0;
  assert.equal((await fetch(url, { method: 'DELETE' })).status, 200);
  assert.deepEqual(calls, ['DELETE /unknowns', ['people', {}], ['log', { is_known: false }]]);
  calls.length = 0;
  assert.equal((await fetch(`${url}/BSCS-1`, { method: 'DELETE' })).status, 400);
  assert.equal((await fetch(url, { method: 'DELETE', headers: { Origin: 'http://evil.example' } })).status, 403);
  assert.deepEqual(calls, []);
});

test('nothing is deleted from the database while the engine is off', async t => {
  let deleted = 0;
  t.mock.method(engine, 'request', async () => { throw new Error('Python engine unavailable'); });
  t.mock.method(Unknown, 'deleteMany', async () => { deleted += 1; return {}; });
  t.mock.method(Detection, 'deleteMany', async () => { deleted += 1; return {}; });
  const url = await serve(t, require('../dashboard/src/routes/unknowns'));
  assert.equal((await fetch(url, { method: 'DELETE' })).status, 503);
  assert.equal(deleted, 0);
});

test('restart asks the engine once and refuses other websites and double clicks', async t => {
  const calls = [];
  t.mock.method(engine, 'request', async (method, path) => { calls.push(`${method} ${path}`); return {}; });
  const url = await serve(t, require('../dashboard/src/routes/system'));
  assert.equal((await fetch(`${url}/restart`, { method: 'POST', headers: { Origin: 'http://evil.example' } })).status, 403);
  const reply = await fetch(`${url}/restart`, { method: 'POST' });
  assert.equal((await reply.json()).data.engine, 'restarted');
  assert.equal((await fetch(`${url}/restart`, { method: 'POST' })).status, 429);
  assert.deepEqual(calls, ['POST /restart']);
});
