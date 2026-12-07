const {test} = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const fs = require('node:fs');
const path = require('node:path');

const PHOTO = 'data:image/jpeg;base64,' + Buffer.from('fake-jpeg-bytes').toString('base64');

function controller({engineError} = {}) {
  const exports = {};
  const writes = [];
  const unlinked = [];
  const engineCalls = [];
  const record = {student_id: 'S1', name: 'Test Person', saved: false, async save() {this.saved = true;}};
  const engine = {
    enrollIdentity: async () => {throw new Error('must not replace the gallery with only the new photos');},
    enrollFromFolder: async payload => {
      engineCalls.push(payload);
      if (engineError) throw Object.assign(new Error(engineError), {statusCode: 400});
      // The engine reports the second new photo as turned too far.
      return {success: true, data: {embeddings: 7, photos: 9, rejected: {[path.basename(writes[1])]: 'pose'}}};
    },
  };
  const fsMock = {promises: {
    mkdir: async () => {},
    writeFile: async file => {writes.push(file);},
    unlink: async file => {unlinked.push(file);},
  }};
  vm.runInNewContext(fs.readFileSync(path.join(__dirname, '../dashboard/src/controllers/studentController.js'), 'utf8'), {
    exports, __dirname: path.join(__dirname, '../dashboard/src/controllers'), console, Buffer, Date, Promise,
    require(name) {
      if (name === '../models/Student') return {findOne: async () => record};
      if (name === '../utils/pythonEngine') return engine;
      if (name === 'fs') return fsMock;
      if (name === 'path') return path;
      throw new Error('Unexpected dependency ' + name);
    },
  });
  return {enroll: exports.enrollStudent, writes, unlinked, engineCalls, record};
}

function response() {
  return {code: 200, status(code) {this.code = code; return this;}, json(body) {this.body = body; return this;}};
}

test('new photos are added to the saved folder and the person is rebuilt from all of them', async () => {
  const c = controller();
  const res = response();
  await c.enroll({params: {id: 'S1'}, body: {images: [PHOTO, PHOTO]}}, res);
  assert.equal(res.code, 200);
  assert.equal(c.engineCalls.length, 1);
  // The controller runs in a separate VM context, so compare plain copies.
  assert.deepEqual(JSON.parse(JSON.stringify(c.engineCalls[0])),
    {identity_id: 'S1', name: 'Test Person', role: 'student', folder: 'S1__Test_Person'});
  assert.deepEqual(c.unlinked, [c.writes[1]]);
  assert.equal(res.body.data.new_photos_used, 1);
  assert.match(res.body.message, /1 of 2 new photos used \(skipped: 1 head turned too far\)/);
  assert.match(res.body.message, /now has 7 face samples/);
  assert.ok(c.record.saved);
});

test('a failed enrollment removes the new photos and reports the engine error', async () => {
  const c = controller({engineError: 'No usable enrollment photos.'});
  const res = response();
  await c.enroll({params: {id: 'S1'}, body: {images: [PHOTO, PHOTO]}}, res);
  assert.equal(res.code, 400);
  assert.equal(res.body.error, 'No usable enrollment photos.');
  assert.deepEqual(c.unlinked.sort(), c.writes.slice().sort());
  assert.equal(c.record.saved, false);
});
