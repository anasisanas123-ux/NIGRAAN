// Talks to the custom-detector trainer (trainer_service.py).
//   - By default the trainer runs on this PC: it is started on first use, like
//     the appearance search service.
//   - Set TRAINER_URL (and TRAINER_TOKEN) in .env to train on another machine;
//     datasets are then uploaded there and the trained weights fetched back.
const fs = require('fs');
const path = require('path');
const http = require('http');
const https = require('https');
const crypto = require('crypto');
const { spawn } = require('child_process');
const P = require('../paths');

function settings(env = process.env) {
  const remote = String(env.TRAINER_URL || '').trim();
  const url = new URL(remote || `http://127.0.0.1:${Number(env.TRAINER_PORT || 5003)}`);
  return { remote: Boolean(remote), url, token: String(env.TRAINER_TOKEN || '') };
}

function createTrainerManager({ env = process.env, logger = console } = {}) {
  const cfg = settings(env);
  const client = cfg.url.protocol === 'https:' ? https : http;
  let child = null;
  let starting = null;

  // body: undefined | object (JSON) | readable stream (raw, e.g. a zip upload)
  // download: a file path to save a binary response to
  function request(method, endpoint, { body, headers = {}, timeout = 60000, download } = {}) {
    return new Promise((resolve, reject) => {
      const json = body !== undefined && typeof body.pipe !== 'function' ? Buffer.from(JSON.stringify(body)) : null;
      const req = client.request({
        protocol: cfg.url.protocol, hostname: cfg.url.hostname, port: cfg.url.port, method, timeout,
        path: cfg.url.pathname.replace(/\/$/, '') + endpoint,
        headers: {
          ...(cfg.token ? { 'X-Trainer-Token': cfg.token } : {}),
          ...(json ? { 'Content-Type': 'application/json', 'Content-Length': json.length } : {}),
          ...headers,
        },
      }, res => {
        if (download && res.statusCode === 200) {
          const out = fs.createWriteStream(download);
          res.pipe(out);
          out.on('finish', () => resolve({ file: download }));
          out.on('error', reject);
          res.on('error', reject);
          return;
        }
        let raw = '';
        res.setEncoding('utf8');
        res.on('data', chunk => { raw += chunk; });
        res.on('end', () => {
          let data;
          try { data = JSON.parse(raw); } catch (_) { return reject(new Error('The trainer returned an invalid response.')); }
          if (res.statusCode >= 400 || data.success === false) {
            return reject(Object.assign(new Error(data.error || `Trainer error ${res.statusCode}`), { statusCode: res.statusCode }));
          }
          resolve(data);
        });
      });
      req.on('timeout', () => req.destroy(new Error('The trainer timed out.')));
      req.on('error', error => reject(Object.assign(new Error(`Trainer unavailable: ${error.message}`), { statusCode: 503 })));
      if (json) req.end(json);
      else if (body) { body.on('error', error => req.destroy(error)); body.pipe(req); }
      else req.end();
    });
  }

  async function healthy() {
    try { return (await request('GET', '/health', { timeout: 3000 })).ready === true; } catch (_) { return false; }
  }

  function ensureService() {
    if (starting) return starting;
    starting = (async () => {
      if (await healthy()) return true;
      if (cfg.remote) throw Object.assign(new Error(`The remote trainer at ${cfg.url.host} is not reachable.`), { statusCode: 503 });
      if (!child) {
        // pythonw: with python.exe Windows opens a console window, and closing it ends the training.
        const python = process.platform === 'win32'
          ? path.join(P.ROOT_DIR, 'venv', 'Scripts', 'pythonw.exe')
          : path.join(P.ROOT_DIR, 'venv', 'bin', 'python');
        const logDir = path.join(P.DATA_DIR, 'logs');
        fs.mkdirSync(logDir, { recursive: true });
        const log = fs.openSync(path.join(logDir, 'trainer_service.log'), 'a');
        child = spawn(python, ['-u', 'trainer_service.py'], {
          // Windows ends ordinary child processes together with their parent. Detached,
          // the trainer keeps running and a job survives a dashboard restart.
          cwd: P.ROOT_DIR, stdio: ['ignore', log, log], windowsHide: true, detached: true,
          env: { ...process.env, TRAINER_HOST: '127.0.0.1', TRAINER_PORT: String(cfg.url.port || 5003) },
        });
        child.unref();
        child.on('exit', code => { logger.warn(`Trainer stopped (exit ${code}). See data/logs/trainer_service.log`); child = null; });
        logger.log('Starting the custom detector trainer...');
      }
      for (let i = 0; i < 90; i++) {
        if (await healthy()) return true;
        if (!child) break;
        await new Promise(r => setTimeout(r, 1000));
      }
      throw Object.assign(new Error('The trainer did not start. See data/logs/trainer_service.log.'), { statusCode: 503 });
    })();
    starting.finally(() => { starting = null; }).catch(() => {});
    return starting;
  }

  async function call(method, endpoint, options) {
    await ensureService();
    return request(method, endpoint, options);
  }

  // Fetch a finished job's weights into data/custom_models/_incoming for the engine to deploy.
  async function downloadWeights(jobId) {
    const folder = path.join(P.DATA_DIR, 'custom_models', '_incoming');
    fs.mkdirSync(folder, { recursive: true });
    const file = path.join(folder, `${jobId}-${crypto.randomBytes(3).toString('hex')}.pt`);
    try {
      await call('GET', `/jobs/${encodeURIComponent(jobId)}/weights`, { download: file, timeout: 600000 });
    } catch (error) {
      fs.rmSync(file, { force: true });
      throw error;
    }
    return file;
  }

  function stopService() {
    if (child) { try { child.kill(); } catch (_) { /* already gone */ } }
  }

  return {
    mode: cfg.remote ? 'remote' : 'local', where: cfg.remote ? cfg.url.host : 'this PC',
    call, ensureService, downloadWeights, stopService,
  };
}

module.exports = { createTrainerManager, settings };
