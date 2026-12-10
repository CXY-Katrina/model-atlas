import test from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtempSync, readFileSync, writeFileSync, cpSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { restoreDiagrams } from '../scripts/restore-hy4-flash-diagrams.mjs';
const source = resolve('docs/models/hy4-flash/diagrams/standalone');
const hash = b => createHash('sha256').update(b).digest('hex');
function fixture(t) {
  const root = mkdtempSync(join(tmpdir(), 'model-atlas-diagram-test-'));
  t.after(() => {
    assert.equal(dirname(resolve(root)), resolve(tmpdir()));
    rmSync(root, { recursive: true, force: true });
  });
  return root;
}
test('fresh output and production HTML match all eight original deliveries', t => {
  const output = join(fixture(t), 'output');
  const restored = restoreDiagrams(source, output);
  assert.equal(restored.length, 8);
  for (const { id, sha256 } of restored) {
    assert.equal(hash(readFileSync(join(output, `${id}.html`))), sha256);
    assert.equal(hash(readFileSync(`dist/models/hy4-flash/diagrams/${id}.html`)), sha256);
  }
});
test('modified template fails instead of publishing a changed diagram', t => {
  const root = fixture(t), copy = join(root, 'source');
  cpSync(source, copy, { recursive: true });
  const path = join(copy, 'templates/overview.html.tmpl');
  writeFileSync(path, readFileSync(path, 'utf8') + 'changed');
  assert.throws(() => restoreDiagrams(copy, join(root, 'output')), /checksum mismatch/);
});
