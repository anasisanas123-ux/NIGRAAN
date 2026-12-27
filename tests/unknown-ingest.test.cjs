const test = require('node:test');
const assert = require('node:assert/strict');
const http = require('node:http');
const express = require('../dashboard/node_modules/express');
const Unknown = require('../dashboard/src/models/Unknown');
const routes = require('../dashboard/src/routes/unknowns');

test('an unknown person without an ID is rejected and not stored', async t => {
  let writes = 0;
  t.mock.method(Unknown, 'findOneAndUpdate', async () => { writes += 1; });
  const app = express();
  app.use(express.json());
  app.use('/', routes);
  const server = http.createServer(app).listen(0, '127.0.0.1');
  await new Promise(resolve => server.once('listening', resolve));
  t.after(() => server.close());
  const post = body => fetch(`http://127.0.0.1:${server.address().port}/ingest`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  });
  for (const body of [{}, { tracker_id: null }, { tracker_id: ' ' }, { tracker_id: { $ne: null } }]) {
    assert.equal((await post(body)).status, 400);
  }
  assert.equal(writes, 0);
  assert.equal((await post({ tracker_id: 'UNK-001', camera_id: 'cam_a' })).status, 201);
  assert.equal(writes, 1);
});
