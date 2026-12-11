const {test} = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const fs = require('node:fs');
const path = require('node:path');

function controller({records = []} = {}) {
  const exports = {};
  const created = [];
  const unknownUpdates = [];
  const Detection = {
    findOne: async () => null,
    create: async doc => {created.push(doc); return {...doc, _id: 'd' + created.length};},
    distinct: async (field, filter) => [...new Set(records
      .filter(r => (filter.is_known === undefined || r.is_known === filter.is_known)
        && (filter.role === undefined || r.role === filter.role))
      .map(r => r[field]))],
  };
  const Unknown = {
    findOneAndUpdate: async (...args) => {unknownUpdates.push(args); return {};},
    countDocuments: async () => 0,
  };
  vm.runInNewContext(fs.readFileSync(path.join(__dirname, '../dashboard/src/controllers/detectionController.js'), 'utf8'), {
    exports, console, Date, Number, Promise, Set, Math, JSON,
    require(name) {
      if (name === '../models/Detection') return Detection;
      if (name === '../models/Unknown') return Unknown;
      return require(name);
    },
  });
  return {exports, created, unknownUpdates};
}

function response() {
  return {code: 200, status(code) {this.code = code; return this;}, json(body) {this.body = body; return this;}};
}
const request = body => ({body, app: {get: () => null}});

test('an exit is stored at the time the person was last seen, with how long they stayed', async () => {
  const c = controller();
  const leftAt = new Date(Date.now() - 30000).toISOString();
  const res = response();
  await c.exports.ingestDetection(request({
    camera_id: 'cam_a', global_person_id: 'UNK-003', person_id: 'UNK-003', person_name: 'UNK-003',
    is_known: false, event_type: 'exited', duration_seconds: 75.5, timestamp: leftAt,
  }), res);
  assert.equal(res.code, 201);
  assert.equal(c.created[0].event_type, 'exited');
  assert.equal(c.created[0].duration_seconds, 75.5);
  assert.equal(c.created[0].timestamp.toISOString(), leftAt);
  // Leaving is not another sighting of the unknown person.
  assert.equal(c.unknownUpdates.length, 0);
});

test('an implausible reported time is replaced by the time the event arrived', async () => {
  const c = controller();
  const before = Date.now();
  await c.exports.ingestDetection(request({
    camera_id: 'cam_a', global_person_id: 'S1', is_known: true, event_type: 'entered',
    timestamp: new Date(Date.now() + 3600 * 1000).toISOString(),
  }), response());
  assert.ok(c.created[0].timestamp.getTime() >= before);
  assert.equal(c.created[0].duration_seconds, null);
});

test('arrivals of unknown people still update their unknown record', async () => {
  const c = controller();
  await c.exports.ingestDetection(request({
    camera_id: 'cam_b', global_person_id: 'UNK-004', is_known: false, event_type: 'first_seen',
  }), response());
  assert.equal(c.unknownUpdates.length, 1);
});

test('today counters count different people, not log records', async () => {
  const c = controller({records: [
    {global_person_id: 'S1', is_known: true, role: 'student'},
    {global_person_id: 'S1', is_known: true, role: 'student'},
    {global_person_id: 'S1', is_known: true, role: 'student'},
    {global_person_id: 'UNK-001', is_known: false, role: 'unknown'},
    {global_person_id: 'UNK-001', is_known: false, role: 'unknown'},
    {global_person_id: 'UNK-002', is_known: false, role: 'unknown'},
  ]});
  const res = response();
  await c.exports.getStats({}, res);
  assert.equal(res.body.data.knownToday, 1);
  assert.equal(res.body.data.unknownToday, 2);
  assert.equal(res.body.data.totalToday, 3);
});
