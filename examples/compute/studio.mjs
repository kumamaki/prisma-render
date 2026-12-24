// The Studio CLI supplies a trusted binary scene on stdin. Keep stdout RGB-only.
import { readFileSync, mkdirSync, writeFileSync, linkSync, unlinkSync } from 'node:fs';
import { join } from 'node:path';
import { create, globals } from 'webgpu';
import { isSoftware, makeKernel } from './kernel.mjs';

async function main() {
  const [width, spp] = process.argv.slice(2, 4).map(Number);
  if (!Number.isInteger(width) || width < 1 || width > 2048 ||
      !Number.isInteger(spp) || spp < 1 || spp > 256) throw Error('Invalid WebGPU budget');
  const progressive = process.argv.indexOf('--progressive', 4);
  const folder = progressive < 0 ? null : process.argv[progressive + 1];
  const bytes = readFileSync(0);
  const backend = { darwin: 'metal', win32: 'd3d12' }[process.platform] ?? 'vulkan';
  const gpu = create(['backend=' + backend]);
  const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw Error('No ' + backend + ' adapter');
  const fallback = isSoftware(adapter.info);
  if (fallback && !process.argv.slice(4, progressive < 0 ? undefined : progressive).includes('--allow-software'))
    throw Error('Software adapter: use --allow-software for validation only');
  const device = await adapter.requestDevice();
  let failure;
  device.addEventListener('uncapturederror', e => { failure = e.error; });
  device.lost.then(info => { if (info.reason !== 'destroyed') failure = Error(info.message); });
  try {
    const code = ['common', 'transport', 'studio'].map(name =>
      readFileSync(new URL(name + '.wgsl', import.meta.url), 'utf8')).join('\n');
    const prepare = await makeKernel(device, globals, 'studio', code);
    device.pushErrorScope('validation');
    const draw = prepare(bytes, 1, width, spp, { rough: 0, aperture: 0, density: 0, marine: 0 });
    const output = Buffer.alloc(width * width * 3);
    function pack(data) {
      for (let j = 0, i = 0; j < data.length; j += 4) {
        output[i++] = data[j];
        output[i++] = data[j + 1];
        output[i++] = data[j + 2];
      }
    }
    const stages = [];
    if (folder) mkdirSync(folder, { mode: 0o700 });
    function checkpoint(data, count) {
      pack(data);
      const path = join(folder, String(count).padStart(3, '0') + '.ppm');
      const header = Buffer.from('P6\n' + width + ' ' + width + '\n255\n');
      const tmp = path + '.partial';
      writeFileSync(tmp, Buffer.concat([header, output]), { flag: 'wx' });
      try { linkSync(tmp, path); } finally { unlinkSync(tmp); }
      stages.push({ spp:count, path });
    }
    const ms = await draw(0, pack, folder ? checkpoint : undefined);
    const error = await device.popErrorScope();
    if (failure || error) throw failure || error;
    const meta = { backend, adapter: adapter.info.description, fallback, stages,
      compute_readback_ms: fallback || folder ? null : ms };
    process.stdout.write(JSON.stringify(meta) + '\n');
    process.stdout.write(output);
  } finally {
    device.destroy();
  }
}
main().catch(error => {
  console.error(error.message);
  process.exitCode = 1;
});
