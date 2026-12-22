import assert from 'node:assert/strict';
import { readdirSync, readFileSync } from 'node:fs';

const read = (path) => readFileSync(new URL('../' + path, import.meta.url), 'utf8');
const built = process.argv.includes('--built');
// Git may check text files out with CRLF line endings (core.autocrlf on Windows).
const headers = read(built ? 'dist/_headers' : 'public/_headers').replace(/\r\n/g, '\n');
const globalHeaders = headers.split('\n/*\n')[1].split(/\n\S/)[0];
for (const name of [
  'Content-Security-Policy', 'Strict-Transport-Security', 'X-Content-Type-Options',
  'X-Frame-Options', 'Referrer-Policy', 'Permissions-Policy',
  'Cross-Origin-Opener-Policy', 'Cross-Origin-Resource-Policy',
]) {
  assert.match(globalHeaders, new RegExp(`^\\s+${name}: .+`, 'm'), `Missing global ${name}`);
}
assert.match(globalHeaders, /\bscript-src 'self';/);
assert.match(globalHeaders, /\bframe-ancestors 'none';/);
assert.match(globalHeaders, /X-Frame-Options: DENY/);
assert.match(globalHeaders, /X-Content-Type-Options: nosniff/);
for (const page of ['/', '/index.html']) {
  const rule = headers.split(`\n${page}\n`)[1]?.split(/\n\S/)[0];
  assert(rule?.includes('no-transform'), `${page}: prevent automatic edge script injection`);
}

const html = read(built ? 'dist/index.html' : 'web/index.html');
const scripts = [...html.matchAll(/<script\b([^>]*)>([\s\S]*?)<\/script>/gi)];
assert(scripts.length >= 2, 'Expected the boot and application scripts');
for (const [, attributes, body] of scripts) {
  assert.match(attributes, /\bsrc=["'][^"']+["']/, 'Scripts require external sources');
  assert.equal(body.trim(), '', 'Inline scripts violate production CSP');
}
const bootPath = scripts[0][1].match(/\bsrc=["']([^"']+)["']/)[1];
assert.match(bootPath, built ? /^\.\/boot\.js$/ : /^\/boot\.js$/);
assert(read(built ? 'dist/boot.js' : 'public/boot.js').includes('atlas.studio.dark'));

// Check literal new-tab links in the app, including multiline JSX anchors.
for (const name of readdirSync(new URL('../app/', import.meta.url), { recursive: true })) {
  if (!name.endsWith('.tsx')) continue;
  const source = read('app/' + name);
  for (const match of source.matchAll(/<a\b(?:(?!<a\b|<\/a>)[\s\S])*?target=["']_blank["'](?:(?!<a\b|<\/a>)[\s\S])*?>/g)) {
    const rel = match[0].match(/\brel=["']([^"']+)["']/)?.[1]?.split(/\s+/) ?? [];
    assert(rel.includes('noopener') && rel.includes('noreferrer'), `${name}: unsafe new-tab link`);
  }
}

const manifest = JSON.parse(read('package.json'));
const lock = JSON.parse(read('package-lock.json'));
const version = manifest.devDependencies.wrangler;
assert.match(version, /^\d+\.\d+\.\d+$/);
assert.equal(lock.packages[''].devDependencies.wrangler, version);
assert.equal(lock.packages['node_modules/wrangler'].version, version);
assert.match(lock.packages['node_modules/wrangler'].integrity, /^sha512-/);
const workflow = read('.github/workflows/atlas.yml');
const deploy = workflow.split('  publish-cloudflare:')[1];
assert.match(deploy, /name: cloudflare-production/);
assert.match(deploy, /npm ci --ignore-scripts/);
assert.match(deploy, /tar --no-same-owner --no-same-permissions/);
assert.match(deploy, /\.\/node_modules\/\.bin\/wrangler deploy/);
assert(!/\bnpx\b/.test(deploy), 'Deploy must use the lockfile-installed CLI');
const install = deploy.indexOf('npm ci --ignore-scripts');
const publish = deploy.indexOf('      - name: Publish to Cloudflare');
assert(install >= 0 && install < publish, 'Install must precede credentialed deploy');
assert(!deploy.slice(0, publish).includes('secrets.CLOUDFLARE_API_TOKEN'), 'Deploy token must be confined to publishing');
console.log(`Validated ${built ? 'built' : 'source'} security headers, scripts, external links and deployment guards.`);
