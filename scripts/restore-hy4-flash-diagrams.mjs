import { createHash } from 'node:crypto';
import { readFileSync, mkdirSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const project = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const source = resolve(project, 'docs/models/hy4-flash/diagrams/standalone');
const output = resolve(project, 'public/models/hy4-flash/diagrams');
const hash = bytes => createHash('sha256').update(bytes).digest('hex');
const checked = (path, expected) => {
  const bytes = readFileSync(path);
  if (hash(bytes) !== expected) throw new Error(`Diagram checksum mismatch: ${path}`);
  return bytes.toString('utf8');
};

// Reassemble the original Archify delivery bytes. No renderer, network or
// machine-local artifacts are needed; all shared blocks and templates are in Git.
export function restoreDiagrams(sourceDir = source, outputDir = output) {
  const manifest = JSON.parse(readFileSync(resolve(sourceDir, 'manifest.json'), 'utf8'));
  if (manifest.version !== 1) throw new Error('Unsupported diagram manifest');
  const shared = new Map();
  for (const [id, checksum] of Object.entries(manifest.shared)) {
    if (!/^[a-f0-9]{64}$/.test(id)) throw new Error('Invalid shared block name');
    shared.set(id, checked(resolve(sourceDir, 'shared', `${id}.html`), checksum));
  }
  const results = [];
  for (const [id, meta] of Object.entries(manifest.diagrams)) {
    if (!/^[a-z]+$/.test(id)) throw new Error('Invalid diagram name');
    const template = checked(resolve(sourceDir, 'templates', `${id}.html.tmpl`), meta.templateSha256);
    const html = template.replace(/@@HY4_SHARED:([a-f0-9]{64})@@/g, (_, block) => {
      if (!shared.has(block)) throw new Error(`Missing shared block: ${block}`);
      return shared.get(block);
    });
    const bytes = Buffer.from(html, 'utf8');
    if (bytes.length !== meta.outputBytes || hash(bytes) !== meta.outputSha256) {
      throw new Error(`Restored diagram does not match original: ${id}`);
    }
    results.push({ id, bytes, sha256: meta.outputSha256 });
  }
  mkdirSync(outputDir, { recursive: true });
  for (const { id, bytes } of results) writeFileSync(resolve(outputDir, `${id}.html`), bytes);
  return results.map(({ id, sha256 }) => ({ id, sha256 }));
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const results = restoreDiagrams();
  console.log(`Restored ${results.length} HY4-Flash diagrams; original SHA-256 checksums verified.`);
}
