// Fewer false alerts: sensitivity per detector, "wrong alert" marks with their
// pictures, ignored spots, and recording normal footage for the Training tab.
const http = require('http');
const express = require('express');
const engine = require('../utils/pythonEngine');
const sameOrigin = require('../utils/sameOrigin');

const ALERT_ID = /^al-\d{14}-[0-9a-f]{6}$/;
const CAMERA = /^[A-Za-z0-9_-]{1,40}$/;

function fail(res, error) {
  const status = error.statusCode && error.statusCode < 600 ? error.statusCode
    : /unavailable|timed out|ECONNREFUSED/i.test(error.message) ? 503 : 500;
  res.status(status).json({ success: false, error: error.message });
}

const router = express.Router();
const alertId = (req, res, next) => (ALERT_ID.test(req.params.id) ? next()
  : res.status(400).json({ success: false, error: 'Invalid alert ID.' }));
const send = (method, endpoint, body, after) => async (req, res) => {
  try {
    const data = (await engine.request(method, endpoint(req), body ? body(req) : undefined)).data;
    if (after) after(req, data);
    res.json({ success: true, data });
  } catch (e) { fail(res, e); }
};

router.put('/sensitivity', sameOrigin, send('PUT', () => '/sensitivity', req => req.body || {},
  (req, list) => req.app.get('io')?.emit('modules_changed', list)));
router.get('/feedback', send('GET', () => '/alert-feedback'));
router.delete('/feedback', sameOrigin, send('DELETE', () => '/alert-feedback'));
router.post('/feedback/:id', sameOrigin, alertId, send('POST', req => `/alert-feedback/${req.params.id}`,
  req => ({ wrong: req.body?.wrong !== false, ignore_spot: req.body?.ignore_spot === true })));
router.delete('/spots/:id', sameOrigin, alertId, send('DELETE', req => `/ignored-spots/${req.params.id}`));

router.get('/feedback/:id/picture', alertId, (req, res) => {
  const upstream = http.get({
    hostname: '127.0.0.1', port: Number(process.env.PYTHON_ENGINE_PORT || 5001),
    path: `/alert-feedback/${req.params.id}/picture`, timeout: 5000,
  }, response => {
    if (response.statusCode !== 200) { response.resume(); return res.status(404).end(); }
    res.set({ 'Content-Type': 'image/jpeg', 'Cache-Control': 'private, max-age=600' });
    response.pipe(res);
    response.on('error', () => res.destroy());
  });
  upstream.on('timeout', () => upstream.destroy(new Error('timeout')));
  upstream.on('error', () => { if (!res.headersSent) res.status(503).end(); });
  res.on('close', () => upstream.destroy());
});

router.get('/normal-footage', send('GET', () => '/normal-footage'));
router.delete('/normal-footage', sameOrigin, send('DELETE', () => '/normal-footage'));
router.post('/normal-footage/:camera/:action', sameOrigin, (req, res, next) => {
  if (!CAMERA.test(req.params.camera)) return res.status(400).json({ success: false, error: 'Invalid camera.' });
  if (!['start', 'stop'].includes(req.params.action)) return res.status(404).json({ success: false, error: 'Unknown action.' });
  next();
}, send('POST', req => `/normal-footage/${req.params.camera}/${req.params.action}`,
  req => (req.params.action === 'start' ? { minutes: Number(req.body?.minutes) || 10 } : {})));

module.exports = router;
