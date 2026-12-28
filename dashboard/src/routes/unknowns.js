const express = require('express');
const router  = express.Router();
const path    = require('path');
const fs      = require('fs');
const ctrl    = require('../controllers/unknownController');
const engine  = require('../utils/pythonEngine');
const sameOrigin = require('../utils/sameOrigin');

router.get('/',                    ctrl.getAllUnknowns);
router.put('/:trackerId/resolve',  ctrl.resolveUnknown);

router.post('/ingest', async (req, res) => {
  try {
    const Unknown = require('../models/Unknown');
    const data    = req.body || {};
    if (typeof data.tracker_id !== 'string' || !data.tracker_id.trim()) {
      return res.status(400).json({ success: false, error: 'tracker_id is required.' });
    }
    await Unknown.findOneAndUpdate(
      { tracker_id: data.tracker_id },
      {
        $set:      { last_seen: new Date(), snapshot_path: data.snapshot_path },
        $inc:      { detection_count: 1 },
        $addToSet: { cameras_seen: data.camera_id }
      },
      { upsert: true, new: true }
    );
    res.status(201).json({ success: true });
  } catch(err) {
    res.status(400).json({ success: false, error: err.message });
  }
});

// The engine found that two unknown IDs are the same person (e.g. UNK-012 was
// created on camera A for someone already known as UNK-011 on camera B).
// Rewrite the history so the log shows one ID.
router.post('/merge', async (req, res) => {
  const { keep, drop } = req.body || {};
  const valid = id => /^UNK-\d{1,6}$/.test(String(id || ''));
  if (!valid(keep) || !valid(drop) || keep === drop) {
    return res.status(400).json({ success: false, error: 'keep and drop must be two different UNK IDs.' });
  }
  try {
    const Unknown = require('../models/Unknown');
    const Detection = require('../models/Detection');
    // Names first (only where the name is the ID itself), then the ID fields.
    await Detection.updateMany({ global_person_id: drop, person_name: drop }, { $set: { person_name: keep } });
    await Detection.updateMany({ global_person_id: drop, student_name: drop }, { $set: { student_name: keep } });
    const moved = await Detection.updateMany({ global_person_id: drop }, { $set: { global_person_id: keep, person_id: keep } });

    const [kept, dropped] = await Promise.all([
      Unknown.findOne({ global_id: keep }).lean(), Unknown.findOne({ global_id: drop }).lean(),
    ]);
    if (dropped) {
      if (kept) {
        const firstSeen = [kept.first_seen, dropped.first_seen].filter(Boolean).sort((a, b) => a - b)[0];
        const latest = new Date(dropped.last_seen) > new Date(kept.last_seen) ? dropped : kept;
        await Unknown.updateOne({ global_id: keep }, {
          $set: { first_seen: firstSeen, last_seen: latest.last_seen, last_camera: latest.last_camera,
            snapshot_path: kept.snapshot_path || dropped.snapshot_path },
          $inc: { detection_count: dropped.detection_count || 0 },
          $addToSet: { cameras_seen: { $each: dropped.cameras_seen || [] },
            local_tracker_ids: { $each: dropped.local_tracker_ids || [] } },
        });
        await Unknown.deleteOne({ global_id: drop });
      } else {
        await Unknown.updateOne({ global_id: drop }, { $set: { global_id: keep, tracker_id: keep } });
      }
    }
    req.app.get('io')?.emit('unknown_merged', { keep, drop });
    console.log(`Unknown IDs merged: ${drop} -> ${keep} (${moved.modifiedCount} log entries updated)`);
    res.json({ success: true, data: { keep, drop, detections_updated: moved.modifiedCount } });
  } catch (err) {
    res.status(500).json({ success: false, error: err.message });
  }
});

// Delete one unknown person, or all of them: the engine's face and body samples
// and picture first, then the database entries, so they cannot come back.
async function deleteUnknowns(req, res) {
  const id = req.params.gid;
  if (id !== undefined && !/^UNK-\d{1,6}$/.test(id)) {
    return res.status(400).json({ success: false, error: 'Unknown ID is not valid.' });
  }
  try {
    const Unknown = require('../models/Unknown');
    const Detection = require('../models/Detection');
    await engine.request('DELETE', id ? `/unknowns/${id}` : '/unknowns');
    const people = await Unknown.deleteMany(id ? { global_id: id } : {});
    const entries = await Detection.deleteMany(id ? { global_person_id: id } : { is_known: false });
    req.app.get('io')?.emit('unknowns_deleted', { id: id || null });
    res.json({ success: true, data: { people: people.deletedCount, log_entries: entries.deletedCount } });
  } catch (err) {
    const offline = /unavailable|timed out/.test(err.message);
    res.status(offline ? 503 : err.statusCode || 500).json({
      success: false,
      error: offline ? 'The AI engine is not running. Start it first, then delete.' : err.message,
    });
  }
}
router.delete('/', sameOrigin, deleteUnknowns);
router.delete('/:gid', sameOrigin, deleteUnknowns);

router.get('/stats', async (req, res) => {
  try {
    const Unknown = require('../models/Unknown');
    const total   = await Unknown.countDocuments({ is_resolved: false });
    res.json({ success: true, data: { totalUnknowns: total } });
  } catch(err) {
    res.status(500).json({ success: false, error: err.message });
  }
});

router.get('/snapshot/:gid', (req, res) => {
  const gid      = req.params.gid;
  const snapPath = path.join(
    __dirname, '..', '..', '..', 'data', 'snapshots', gid + '.jpg'
  );
  if(fs.existsSync(snapPath)){
    res.sendFile(snapPath);
  } else {
    res.status(404).json({ error: 'Snapshot not found' });
  }
});

module.exports = router;