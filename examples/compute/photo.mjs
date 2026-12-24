// Native Dawn runner for the Studio Photoreal packet. Stdout is JSON, newline,
// then little-endian float32 RGB sums and luminance-squared sum for each pixel.
import { readFileSync } from 'node:fs';
import { elapsed, isSoftware } from './kernel.mjs';

const backend = { darwin: 'metal', win32: 'd3d12' }[process.platform] ?? 'vulkan';

async function main() {
  const args = process.argv.slice(2);
  const probe = args[0] === '--probe';
  // Dynamic import lets the probe distinguish a missing native runtime from
  // an installed runtime that cannot discover a device.
  let api;
  try { api = await import('webgpu'); }
  catch (error) {
    if (probe) {
      console.log(JSON.stringify({ reason: `webgpu unavailable: ${error.code ?? error.message}` }));
      return;
    }
    throw error;
  }
  const gpu = api.create(['backend=' + backend]);
  const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
  const reason = `No ${backend} WebGPU adapter`;
  if (!adapter) {
    if (probe) { console.log(JSON.stringify({ reason })); return; }
    throw Error(reason);
  }
  const fallback = isSoftware(adapter.info);
  const meta = { backend, adapter: adapter.info.description ?? '', fallback };
  if (probe) { console.log(JSON.stringify(meta)); return; }
  if (fallback && !args.includes('--allow-software')) {
    throw Error('Software adapter: use --allow-software for validation only');
  }
  const [width, spp] = args.slice(0, 2).map(Number);
  if (!Number.isInteger(width) || width < 1 || width > 2048 ||
      !Number.isInteger(spp) || spp < 1 || spp > 256) throw Error('Invalid Photoreal GPU budget');
  const bytes = readFileSync(0);
  if (bytes.length < 192 || bytes.length % 4 || bytes.readUInt32LE(0) !== 0x31504750 ||
      bytes.readUInt32LE(4) !== bytes.length / 4) throw Error('Invalid PGP1 packet');
  const pixels = width * width;
  const length = pixels * 16;
  const storage = Math.max(bytes.length, length);
  if (storage > adapter.limits.maxStorageBufferBindingSize || storage > adapter.limits.maxBufferSize) {
    throw Error('Photoreal storage exceeds adapter limits');
  }
  const device = await adapter.requestDevice({ requiredLimits: {
    maxStorageBufferBindingSize: storage, maxBufferSize: storage,
  } });
  let failure;
  device.addEventListener('uncapturederror', e => { failure = e.error; });
  device.lost.then(info => { if (info.reason !== 'destroyed') failure = Error(info.message || 'Device lost'); });
  try {
    const { GPUBufferUsage: usage, GPUMapMode } = api.globals;
    const { queue } = device;
    device.pushErrorScope('validation');
    const code = readFileSync(new URL('photo.wgsl', import.meta.url), 'utf8');
    const module = device.createShaderModule({ code });
    const messages = (await module.getCompilationInfo()).messages.filter(m => m.type === 'error');
    if (messages.length) throw Error(messages.map(m => `${m.lineNum}:${m.linePos}: ${m.message}`).join('\n'));
    const pipeline = await device.createComputePipelineAsync({
      layout: 'auto', compute: { module, entryPoint: 'main' },
    });
    const scene = device.createBuffer({ size: bytes.length, usage: usage.STORAGE | usage.COPY_DST });
    const params = device.createBuffer({ size: 32, usage: usage.UNIFORM | usage.COPY_DST });
    const sums = device.createBuffer({ size: length, usage: usage.STORAGE | usage.COPY_SRC });
    const readback = device.createBuffer({ size: length, usage: usage.COPY_DST | usage.MAP_READ });
    const group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0),
      entries: [scene, params, sums].map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
    const start = performance.now();
    queue.writeBuffer(scene, 0, bytes);
    const uniform = new Uint32Array(8);
    uniform[0] = width;
    // Bound work per submitted command buffer, including at 32 bounces.
    const tile = 16384, batch = 4;
    for (let base = 0; base < pixels; base += tile) {
      const end = Math.min(base + tile, pixels);
      uniform[3] = base;
      uniform[4] = end;
      for (let first = 0; first < spp; first += batch) {
        uniform[1] = first;
        uniform[2] = Math.min(first + batch, spp);
        queue.writeBuffer(params, 0, uniform);
        const encoder = device.createCommandEncoder();
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, group);
        pass.dispatchWorkgroups(Math.ceil((end - base) / 64));
        pass.end();
        queue.submit([encoder.finish()]);
        await queue.onSubmittedWorkDone();
        if (failure) throw failure;
      }
    }
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(sums, 0, readback, 0, length);
    queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const output = Buffer.from(new Uint8Array(readback.getMappedRange()));
    readback.unmap();
    const error = await device.popErrorScope();
    if (failure || error) throw failure || error;
    process.stdout.write(JSON.stringify({ ...meta, compute_readback_ms: fallback ? null : elapsed(start) }) + '\n');
    process.stdout.write(output);
  } finally {
    device.destroy();
  }
}
main().catch(error => {
  console.error(error.message);
  process.exitCode = 1;
});
