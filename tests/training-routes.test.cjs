const test = require('node:test');
const assert = require('node:assert/strict');
const http = require('node:http');
const express = require('../dashboard/node_modules/express');
const trainingRoutes = require('../dashboard/src/routes/training');
const { settings } = require('../dashboard/src/services/trainerManager');

function fakeTrainer() {
  const calls = [];
  return {
    calls, mode: 'local', where: 'this PC',
    async ensureService() {},
    async call(method, endpoint, options = {}) {
      calls.push({ method, endpoint, body: options.body, headers: options.headers });
      if (endpoint === '/health') return { ready: true, device: 'GPU' };
      if (endpoint === '/datasets' && method === 'POST') {
        let size = 0;
        for await (const chunk of options.body) size += chunk.length;
        return { data: { id: 'ds-1', size } };
      }
      return { data: [] };
    },
  };
}

async function serve(trainer, run) {
  const app = express();
  app.use(express.json());
  app.use('/api/training', trainingRoutes(trainer));
  const server = http.createServer(app).listen(0);
  try { await run(`http://127.0.0.1:${server.address().port}/api/training`); } finally { server.close(); }
}

test('trainer settings: local by default, remote with TRAINER_URL', () => {
  const local = settings({});
  assert.equal(local.remote, false);
  assert.equal(local.url.port, '5003');
  const remote = settings({ TRAINER_URL: 'https://gpu-box:8443/trainer', TRAINER_TOKEN: 'secret' });
  assert.equal(remote.remote, true);
  assert.equal(remote.url.hostname, 'gpu-box');
  assert.equal(remote.token, 'secret');
});

test('routes proxy to the trainer, stream uploads and reject bad IDs', async () => {
  const trainer = fakeTrainer();
  await serve(trainer, async base => {
    const status = await (await fetch(`${base}/status`)).json();
    assert.deepEqual(status.data, { mode: 'local', where: 'this PC', ready: true, device: 'GPU' });

    const zip = Buffer.alloc(5000, 1);
    const upload = await fetch(`${base}/datasets`, { method: 'POST', body: zip,
      headers: { 'Content-Type': 'application/zip', 'X-Dataset-Name': 'Hard%20hats', 'X-Dataset-Type': 'violence' } });
    assert.equal(upload.status, 202);
    assert.equal((await upload.json()).data.size, 5000);
    const sent = trainer.calls.find(c => c.endpoint === '/datasets');
    assert.equal(sent.headers['X-Dataset-Name'], 'Hard hats');
    assert.equal(sent.headers['X-Dataset-Type'], 'violence');

    const job = await fetch(`${base}/jobs`, { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ dataset_id: 'ds-1', epochs: 5 }) });
    assert.equal(job.status, 201);
    assert.deepEqual(trainer.calls.at(-1).body, { dataset_id: 'ds-1', epochs: 5 });

    assert.equal((await fetch(`${base}/jobs/..%2Fevil`)).status, 400);
    assert.equal((await fetch(`${base}/datasets/bad id`, { method: 'DELETE' })).status, 400);
  });
});

test('trainer errors keep their status code', async () => {
  const trainer = fakeTrainer();
  trainer.call = async () => { throw Object.assign(new Error('Job not found.'), { statusCode: 404 }); };
  await serve(trainer, async base => {
    const res = await fetch(`${base}/jobs/job-1`);
    assert.equal(res.status, 404);
    assert.equal((await res.json()).error, 'Job not found.');
  });
});
