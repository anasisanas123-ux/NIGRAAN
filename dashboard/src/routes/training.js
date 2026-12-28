// Custom detector training (Training tab): datasets and jobs live in the
// trainer; deployed detectors live in the engine.
const express = require('express');
const fs = require('fs');
const engine = require('../utils/pythonEngine');

const SAFE_ID = /^[A-Za-z0-9_-]{1,80}$/;
const MAX_ZIP_BYTES = Number(process.env.TRAINER_MAX_UPLOAD_MB || 8192) * 1048576;

function fail(res, error) {
  const status = error.statusCode && error.statusCode < 600 ? error.statusCode
    : /unavailable|timed out|ECONNREFUSED|not reachable/i.test(error.message) ? 503 : 500;
  res.status(status).json({ success: false, error: error.message });
}

module.exports = function trainingRoutes(trainer) {
  const router = express.Router();
  const id = (req, res, next) => (SAFE_ID.test(req.params.id) ? next()
    : res.status(400).json({ success: false, error: 'Invalid ID.' }));
  const proxy = (method, endpoint) => async (req, res) => {
    try {
      const target = typeof endpoint === 'function' ? endpoint(req) : endpoint;
      const result = await trainer.call(method, target, method === 'POST' ? { body: req.body || {} } : {});
      res.status(method === 'POST' && target === '/jobs' ? 201 : 200).json({ success: true, data: result.data ?? null });
    } catch (e) { fail(res, e); }
  };

  router.get('/status', async (req, res) => {
    try {
      await trainer.ensureService();
      const health = await trainer.call('GET', '/health');
      res.json({ success: true, data: { mode: trainer.mode, where: trainer.where, ...health } });
    } catch (e) { fail(res, e); }
  });

  // A dataset zip is the raw request body (streamed to the trainer, not buffered).
  router.post('/datasets', async (req, res) => {
    const declared = Number(req.get('content-length') || 0);
    if (declared > MAX_ZIP_BYTES) return res.status(413).json({ success: false, error: 'The zip is too large.' });
    const name = decodeURIComponent(String(req.get('x-dataset-name') || '')).replace(/[\x00-\x1f]/g, '').slice(0, 80);
    const kind = req.get('x-dataset-type') === 'violence' ? 'violence' : 'detection';
    try {
      await trainer.ensureService();
      const result = await trainer.call('POST', '/datasets', {
        body: req, timeout: 3600000,
        headers: { 'Content-Type': 'application/zip', 'X-Dataset-Name': name || 'Dataset', 'X-Dataset-Type': kind,
          ...(declared ? { 'Content-Length': declared } : {}) },
      });
      res.status(202).json({ success: true, data: result.data });
    } catch (e) { fail(res, e); }
  });
  router.get('/datasets', proxy('GET', '/datasets'));
  router.delete('/datasets/:id', id, proxy('DELETE', req => `/datasets/${req.params.id}`));

  router.get('/jobs', proxy('GET', '/jobs'));
  router.post('/jobs', proxy('POST', '/jobs'));
  router.get('/jobs/:id', id, proxy('GET', req => `/jobs/${req.params.id}`));
  router.post('/jobs/:id/cancel', id, proxy('POST', req => `/jobs/${req.params.id}/cancel`));
  router.delete('/jobs/:id', id, proxy('DELETE', req => `/jobs/${req.params.id}`));

  // Deploy: fetch the trained weights and hand them to the engine, as a new
  // detector or as a new version of an existing one (model_id).
  router.post('/jobs/:id/deploy', id, async (req, res) => {
    let file = null;
    try {
      const job = (await trainer.call('GET', `/jobs/${req.params.id}`)).data;
      if (job.state !== 'done' || !job.has_weights) return res.status(409).json({ success: false, error: 'Only a finished job can be deployed.' });
      file = await trainer.downloadWeights(req.params.id);
      const report = job.report || {};
      if (job.type === 'violence') {
        const data = (await engine.request('POST', '/violence-model', {
          weights_file: file, threshold: report.threshold, job_id: job.id, dataset: job.dataset_name,
          metrics: { accuracy: report.accuracy, precision: report.precision, recall: report.recall, f1: report.f1, verdict: report.verdict },
        })).data;
        req.app.get('io')?.emit('custom_models_changed');
        return res.status(201).json({ success: true, data });
      }
      const model = (await engine.request('POST', '/custom-models', {
        name: String(req.body?.name || job.name).slice(0, 80), model_id: req.body?.model_id || undefined,
        weights_file: file, classes: job.classes, job_id: job.id, dataset: job.dataset_name, imgsz: job.imgsz,
        threshold: report.suggested_threshold,
        metrics: { accuracy: report.accuracy, map50: report.map50, map50_95: report.map50_95, precision: report.precision, recall: report.recall, verdict: report.verdict },
      })).data;
      req.app.get('io')?.emit('custom_models_changed');
      res.status(201).json({ success: true, data: model });
    } catch (e) {
      if (file) fs.rm(file, { force: true }, () => {});
      fail(res, e);
    }
  });

  // Violence model versions (original + fine-tuned), switch or roll back
  router.get('/violence', async (req, res) => {
    try { res.json({ success: true, data: (await engine.request('GET', '/violence-model')).data }); } catch (e) { fail(res, e); }
  });
  router.put('/violence', async (req, res) => {
    try {
      const body = req.body?.delete_version !== undefined ? { delete_version: req.body.delete_version } : { active_version: req.body?.active_version };
      const data = (await engine.request('PUT', '/violence-model', body)).data;
      req.app.get('io')?.emit('custom_models_changed');
      res.json({ success: true, data });
    } catch (e) { fail(res, e); }
  });

  // Deployed detectors (in the engine)
  router.get('/models', async (req, res) => {
    try { res.json({ success: true, data: (await engine.request('GET', '/custom-models')).data }); } catch (e) { fail(res, e); }
  });
  router.put('/models/:id', id, async (req, res) => {
    try {
      const data = (await engine.request('PUT', `/custom-models/${req.params.id}`, req.body || {})).data;
      req.app.get('io')?.emit('custom_models_changed');
      res.json({ success: true, data });
    } catch (e) { fail(res, e); }
  });
  router.delete('/models/:id', id, async (req, res) => {
    try {
      await engine.request('DELETE', `/custom-models/${req.params.id}`);
      req.app.get('io')?.emit('custom_models_changed');
      res.json({ success: true });
    } catch (e) { fail(res, e); }
  });

  return router;
};
