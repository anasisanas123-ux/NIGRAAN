// Restart the AI engine from the dashboard, also when it has crashed or hangs.
const express = require('express');
const fs = require('fs');
const path = require('path');
const { execFile, spawn } = require('child_process');
const P = require('../paths');
const engine = require('../utils/pythonEngine');
const sameOrigin = require('../utils/sameOrigin');

const router = express.Router();
let busyUntil = 0;

// Stop a hung engine, but only if the recorded process really is this project's engine.
function stopHungEngine() {
  return new Promise(resolve => {
    let pid = '';
    try { pid = fs.readFileSync(path.join(P.DATA_DIR, 'logs', 'engine.pid'), 'utf8').trim(); } catch (_) { /* never started */ }
    if (!/^\d+$/.test(pid) || process.platform !== 'win32') return resolve();
    const script = `$p=Get-CimInstance Win32_Process -Filter 'ProcessId=${pid}'; `
      + "if($p -and $p.Name -match 'python' -and $p.CommandLine -match 'main\\.py'){Stop-Process -Id $p.ProcessId -Force; Wait-Process -Id $p.ProcessId -Timeout 10 -ErrorAction SilentlyContinue}";
    execFile('powershell.exe', ['-NoProfile', '-Command', script], { windowsHide: true, timeout: 20000 }, () => resolve());
  });
}

function startEngine() {
  const python = process.platform === 'win32'
    ? path.join(P.ROOT_DIR, 'venv', 'Scripts', 'python.exe')
    : path.join(P.ROOT_DIR, 'venv', 'bin', 'python');
  if (!fs.existsSync(python)) throw new Error('Python was not found in the project\'s venv folder.');
  const logs = path.join(P.DATA_DIR, 'logs');
  fs.mkdirSync(logs, { recursive: true });
  const log = fs.openSync(path.join(logs, 'engine_live.log'), 'a');
  const child = spawn(python, ['-u', 'main.py'], {
    cwd: P.ROOT_DIR, detached: true, windowsHide: true, stdio: ['ignore', log, log],
  });
  child.on('error', error => console.error('Engine start failed:', error.message));
  child.unref();
  fs.closeSync(log);
}

router.post('/restart', sameOrigin, async (req, res) => {
  if (Date.now() < busyUntil) {
    return res.status(429).json({ success: false, error: 'A restart is already in progress.' });
  }
  busyUntil = Date.now() + 20000;
  try {
    let how = 'restarted';
    try {
      await engine.request('POST', '/restart', {}, 8000);
    } catch (_) {
      how = 'started';
      await stopHungEngine();
      startEngine();
    }
    req.app.get('io')?.emit('system_restarting');
    res.json({ success: true, data: { engine: how } });
  } catch (error) {
    busyUntil = 0;
    res.status(500).json({ success: false, error: error.message });
  }
});

module.exports = router;
