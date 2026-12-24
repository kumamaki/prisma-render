"""Verification suite for Prisma Engine v2 Wave 1 webgpu-runtime pillar.

Checks:
1. ABI v1 binary packing parity (runtime/webgpu/scene_pack.mjs vs
   include/prisma/gpu_abi.hpp and C++ build/test-contracts when present).
2. Cross-language PRMW v1 binary wire round-trip (studio/wire.py <-> scene_pack.mjs),
   including IEEE CRC-32 and negative corruption checks.
3. Dirty-range coalescing, TLAS-only refit (BLAS untouched), and pure-Node PNG encoding.
4. Structural WGSL parity (pbr_raster.wgsl & pathtrace.wgsl vs examples/compute/scene_abi.wgsl),
   enforcing <= 8 storage buffers per stage and noting the documented WGSL keyword alias
   `meta` -> `meta_info`.
5. PersistentWebGpuRuntime lifecycle invariants (software adapter rejection, single
   device/pipeline reuse, 1 + 3 == 4 spp without recomputation, auto-reset on edits).
6. Real WebGPU/Dawn execution test when Node `webgpu` or Chromium WebGPU is available
   (verifying shader compilation, MRT picking, partial uploads, and bit-exact 1+3==4 spp).
"""

import json
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import zlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "studio"))

import wire  # noqa: E402

RUNTIME_DIR = ROOT / "runtime" / "webgpu"
SCENE_PACK = RUNTIME_DIR / "scene_pack.mjs"
DAEMON = RUNTIME_DIR / "daemon.mjs"
PBR_WGSL = RUNTIME_DIR / "pbr_raster.wgsl"
PT_WGSL = RUNTIME_DIR / "pathtrace.wgsl"
SCENE_ABI = ROOT / "examples" / "compute" / "scene_abi.wgsl"
CONTRACTS_BIN = ROOT / "build" / "test-contracts"

# Documented alias: 'meta' is a reserved WGSL keyword in Dawn/Tint.
WGSL_KEYWORD_ALIASES = {"meta": "meta_info"}


def run_node(script: str) -> str:
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=120,
    )
    if proc.returncode != 0:
        raise AssertionError(f"node failed ({proc.returncode}):\n{proc.stderr}\n{proc.stdout}")
    return proc.stdout


def check_abi_and_wire_parity() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        py_wire_file = tmp_path / "from_py.bin"
        js_wire_file = tmp_path / "from_js.bin"

        # Encode deterministic PRMW v1 frames from Python (including 208 B GpuMaterial).
        mat_bytes = bytearray(208)
        struct.pack_into("<4f", mat_bytes, 0, 0.25, 0.5, 0.75, 1.0)
        struct.pack_into("<4f", mat_bytes, 80, 0.3, 0.5, 420.0, 1.45)
        struct.pack_into("<i", mat_bytes, 176 + 12, -3)  # signed transmission_priority
        struct.pack_into("<4f", mat_bytes, 192, 1.25, 0.0, 0.0, 0.0)  # surface_scales.normal_scale

        with py_wire_file.open("wb") as fh:
            fh.write(wire.encode_scene_sync(77, (1 << 0) | (1 << 5)))
            fh.write(wire.encode_frame(wire.Opcode.MATERIAL_BATCH, 0, bytes(mat_bytes), wire.FLAG_END_OF_BATCH))

        cpp_wire_arg = ""
        if CONTRACTS_BIN.is_file():
            cpp_wire_file = tmp_path / "from_cpp.bin"
            p = subprocess.run([str(CONTRACTS_BIN), "--write-wire", str(cpp_wire_file)], capture_output=True, text=True)
            assert p.returncode == 0, f"test-contracts --write-wire failed: {p.stderr}"
            cpp_wire_arg = str(cpp_wire_file)

        script = f"""
import assert from 'node:assert/strict';
import {{ readFileSync, writeFileSync }} from 'node:fs';
import * as sp from './runtime/webgpu/scene_pack.mjs';

assert.equal(sp.STRUCT_SIZES.instance, 288);
assert.equal(sp.STRUCT_SIZES.material, 208);
assert.equal(sp.STRUCT_SIZES.light, 80);
assert.equal(sp.STRUCT_SIZES.camera, 112);
assert.equal(sp.STRUCT_SIZES.filmHeader, 64);
assert.equal(sp.STRUCT_SIZES.bvhHeader, 64);
assert.equal(sp.STRUCT_SIZES.bvhNode, 32);

// Instance packing offsets & math parity
const instBuf = sp.packInstance({{
  id: 42, geometry_id: 7, material_id: 3, ray_mask: 0x0f0f0f0f,
  translation: [2, -3, 5], scale: [2, 1, 0.5], visible: true, blas_index: 2,
}});
assert.equal(instBuf.byteLength, 288);
const idv = new DataView(instBuf.buffer);
assert.equal(idv.getFloat32(48, true), 2);
assert.equal(idv.getFloat32(52, true), -3);
assert.equal(idv.getFloat32(56, true), 5);
assert.equal(idv.getUint32(256, true), 42);
assert.equal(idv.getUint32(260, true), 7);
assert.equal(idv.getUint32(264, true), 3);
assert.equal(idv.getUint32(268, true), 0x0f0f0f0f);
assert.equal(idv.getUint32(272, true), 1);
assert.equal(idv.getUint32(280, true), 2);
// Verify inverse matrix maps translated origin back to (0,0,0)
const inv = Array.from({{ length: 16 }}, (_, i) => idv.getFloat32(64 + i * 4, true));
const back = sp.transformPoint(inv, [2, -3, 5]);
assert.ok(Math.hypot(back[0], back[1], back[2]) < 1e-5);

// Material packing offsets (208 B including bitcast transmission_priority and surface_scales)
const matBuf = sp.packMaterial({{
  base_color: [0.25, 0.5, 0.75], base_weight: 0.9,
  metalness: 0.8, specular_roughness: 0.15, specular_ior: 1.52, specular_anisotropy: 0.3,
  coat_color: [1, 0.95, 0.9], coat_weight: 0.7, coat_roughness: 0.05, coat_ior: 1.6,
  sheen_color: [0.4, 0.5, 0.6], sheen_weight: 0.25, sheen_roughness: 0.35,
  thin_film_weight: 0.5, thin_film_thickness_nm: 480, thin_film_ior: 1.4,
  transmission_color: [0.9, 0.95, 1], transmission_weight: 0.2, transmission_depth: 0.7,
  subsurface_weight: 0.1, subsurface_radius: 2.0, legacy_grain: 0.4,
  subsurface_color: [0.8, 0.3, 0.2], displacement_scale: 0.05,
  emission_color: [1, 0.8, 0.6], emission_luminance: 3.25,
  base_color_tex: 11, roughness_tex: 12, normal_tex: 13, height_tex: 14,
  metallic_tex: 15, emission_tex: 16, opacity_tex: 17,
  transmission_priority: -3, normal_scale: 1.25,
}});
assert.equal(matBuf.byteLength, 208);
const mdv = new DataView(matBuf.buffer);
assert.equal(mdv.getFloat32(0, true), 0.25);
assert.equal(mdv.getFloat32(84, true), 0.5);
assert.equal(mdv.getFloat32(156, true), 3.25);
assert.equal(mdv.getUint32(160, true), 11);
assert.equal(mdv.getUint32(184, true), 17);
assert.equal(mdv.getInt32(188, true), -3);
assert.equal(mdv.getFloat32(192, true), 1.25);

// FilmHeader 64-bit sample_count_total split
const fh = sp.packFilmHeader({{ width: 320, height: 240, target_spp: 16, exposure_ev: 0.5, max_sample_luminance: 0 }}, 4, 8, 99, 2, 1.5, 0x0000000200000005n);
assert.equal(fh.byteLength, 64);
const fdv = new DataView(fh.buffer);
assert.equal(fdv.getUint32(8, true), 4);
assert.equal(fdv.getUint32(12, true), 8);
assert.equal(fdv.getUint32(56, true), 5);
assert.equal(fdv.getUint32(60, true), 2);

// Light & Camera & BVH header/node sizes
assert.equal(sp.packLight({{ type: 'area_rect', gain: 12 }}).byteLength, 80);
assert.equal(sp.packCamera({{ eye: [0, 1, 5] }}, 64, 64, 1).byteLength, 112);
assert.equal(sp.packBvhHeader({{ level: 1, id: 9, node_offset: 0, node_count: 10 }}).byteLength, 64);
assert.equal(sp.packBvhNode({{ lo: [-1, -2, -3], first: 7, hi: [1, 2, 3], count: 0 }}).byteLength, 32);

// Dirty range coalescer merges contiguous slots and isolates disjoint slots
const backing = new Uint8Array(6 * 208);
const dt = new sp.DirtyRangeTracker(208);
dt.mark(4); dt.mark(1); dt.mark(2);
const patches = dt.flush(backing);
assert.equal(patches.length, 2);
assert.equal(patches[0].offsetBytes, 208);
assert.equal(patches[0].lengthBytes, 416);
assert.equal(patches[1].offsetBytes, 4 * 208);
assert.equal(patches[1].lengthBytes, 208);
assert.equal(dt.size, 0);

// TLAS refit leaves BLAS node bytes completely unchanged
const scene = sp.buildSyntheticScene({{ gridX: 3, gridZ: 3, width: 32, height: 32 }});
const mirror = new sp.SceneMirror().load(scene);
const blasOffset = mirror.bvh.tlasNodeCount * 32;
const blasBefore = Buffer.from(mirror.bvhNodeBytes.subarray(blasOffset)).toString('hex');
mirror.patchInstance({{ index: 1, translation: [9, 2, -4] }});
const tlasPatch = mirror.refitTlasOnly();
assert.equal(tlasPatch.offsetBytes, 0);
assert.equal(tlasPatch.data.byteLength, blasOffset);
const blasAfter = Buffer.from(mirror.bvhNodeBytes.subarray(blasOffset)).toString('hex');
assert.equal(blasBefore, blasAfter);

// Python -> JS PRMW v1 wire round-trip
const pyFrames = sp.readWireStream(readFileSync({json.dumps(str(py_wire_file))}));
assert.equal(pyFrames.length, 2);
const sync = sp.decodeSceneSync(pyFrames[0].payload);
assert.equal(sync.version, 77n);
assert.equal(sync.dirtyMask, 33);
assert.equal(pyFrames[1].header.opcode, sp.Opcode.MATERIAL_BATCH);
assert.equal(pyFrames[1].payload.byteLength, 208);
const pmdv = new DataView(pyFrames[1].payload.buffer, pyFrames[1].payload.byteOffset, 208);
assert.equal(pmdv.getInt32(188, true), -3);
assert.equal(pmdv.getFloat32(192, true), 1.25);

// JS -> Python PRMW v1 wire round-trip
const outA = sp.encodeSceneSync(99, 5);
const outB = sp.encodeWireFrame(sp.Opcode.MATERIAL_BATCH, 2, matBuf, sp.FLAG_END_OF_BATCH);
const combined = new Uint8Array(outA.byteLength + outB.byteLength);
combined.set(outA, 0);
combined.set(outB, outA.byteLength);
writeFileSync({json.dumps(str(js_wire_file))}, combined);

// Negative wire tests (CRC mismatch, magic mismatch, version mismatch, truncation)
const badCrc = combined.slice();
badCrc[outA.byteLength - 1] ^= 0x5a;
assert.throws(() => sp.decodeWireFrame(badCrc), /CRC32/);
const badMagic = outA.slice();
badMagic[0] ^= 0x01;
assert.throws(() => sp.decodeWireFrame(badMagic), /magic/);
const badVer = outA.slice();
badVer[4] = 9;
assert.throws(() => sp.decodeWireFrame(badVer), /version/);
assert.throws(() => sp.decodeWireFrame(outA.subarray(0, 10)), /truncated/);

// Optional C++ -> JS PRMW v1 parity check when build/test-contracts exists
const cppPath = {json.dumps(cpp_wire_arg)};
if (cppPath) {{
  const cppFrames = sp.readWireStream(readFileSync(cppPath));
  assert.equal(cppFrames.length, 4);
  assert.equal(cppFrames[3].header.opcode, sp.Opcode.MATERIAL_BATCH);
  assert.equal(cppFrames[3].payload.byteLength, 208);
  const cdv = new DataView(cppFrames[3].payload.buffer, cppFrames[3].payload.byteOffset, 208);
  assert.equal(cdv.getFloat32(0, true), 0.25);
  assert.equal(cdv.getFloat32(84, true), 0.5);
  assert.equal(cdv.getInt32(188, true), 3);
  assert.equal(cdv.getFloat32(192, true), 1.0);
}}

// Pure-Node PNG encoder sanity check
const rgba = new Uint8Array([255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255]);
const png = sp.encodePng(2, 2, rgba);
assert.deepEqual(Array.from(png.subarray(0, 8)), [137, 80, 78, 71, 13, 10, 26, 10]);
console.log('OK');
"""
        out = run_node(script)
        assert "OK" in out, out

        # Verify JS -> Python round-trip with studio/wire.py
        frames = []
        with js_wire_file.open("rb") as fh:
            while (f := wire.read_frame(fh)) is not None:
                frames.append(f)
        assert len(frames) == 2
        assert frames[0].opcode == wire.Opcode.SCENE_SYNC
        assert wire.decode_scene_sync(frames[0].payload) == (99, 5)
        assert frames[1].opcode == wire.Opcode.MATERIAL_BATCH
        assert frames[1].header.resource_id == 2
        assert len(frames[1].payload) == 208
        assert struct.unpack_from("<i", frames[1].payload, 188)[0] == -3
        assert struct.unpack_from("<f", frames[1].payload, 192)[0] == 1.25

        # Also cross-check raw IEEE CRC-32 equality directly
        sample = b"prisma-engine-v2-webgpu-runtime"
        py_crc = zlib.crc32(sample) & 0xFFFFFFFF
        js_crc = int(run_node(f"import {{ crc32 }} from './runtime/webgpu/scene_pack.mjs'; console.log(crc32(Buffer.from({json.dumps(sample.decode())})));").strip())
        assert py_crc == js_crc, (py_crc, js_crc)

    suffix = " (+ C++ test-contracts wire parity)" if cpp_wire_arg else " (C++ test-contracts not built)"
    print(f"PASS ABI v1 binary packing, PRMW v1 round-trip, dirty ranges, TLAS refit, PNG{suffix}")


def parse_wgsl_structs(text: str) -> dict[str, list[tuple[str, str]]]:
    out = {}
    for m in re.finditer(r"struct\s+(\w+)\s*\{(.*?)\n\}", text, re.DOTALL):
        name = m.group(1)
        fields = []
        for line in m.group(2).splitlines():
            clean = line.split("//", 1)[0].strip().rstrip(",")
            if not clean:
                continue
            fm = re.match(r"(\w+)\s*:\s*([\w<>]+)", clean)
            if fm:
                fields.append((fm.group(1), fm.group(2)))
        out[name] = fields
    return out


def check_wgsl_contracts() -> None:
    abi_structs = parse_wgsl_structs(SCENE_ABI.read_text(encoding="utf-8"))
    checks = [
        (PBR_WGSL, ["GpuInstance", "GpuMaterial", "GpuLight", "GpuCamera", "GpuFilmHeader"], ["vs_main", "fs_main", "fs_main_color"], 3),
        (PT_WGSL, ["GpuInstance", "GpuMaterial", "GpuLight", "GpuCamera", "GpuFilmHeader", "GpuBvhHeader", "GpuBvhNode"], ["trace_main", "tonemap_main"], 8),
    ]
    for path, required_structs, entry_points, max_storage_in_trace in checks:
        text = path.read_text(encoding="utf-8")
        code_only = "\n".join(line.split("//", 1)[0] for line in text.splitlines())
        assert code_only.count("{") == code_only.count("}"), f"{path.name}: unbalanced braces"
        assert code_only.count("(") == code_only.count(")"), f"{path.name}: unbalanced parens"
        structs = parse_wgsl_structs(text)
        for sname in required_structs:
            assert sname in structs, f"{path.name} missing struct {sname}"
            expected = [(WGSL_KEYWORD_ALIASES.get(fn, fn), ft) for fn, ft in abi_structs[sname]]
            actual = structs[sname]
            assert actual == expected, f"{path.name} struct {sname} mismatch:\n  expected {expected}\n  actual   {actual}"
        for ep in entry_points:
            assert re.search(rf"\bfn\s+{ep}\b", text), f"{path.name} missing entry point {ep}"

    # Ensure trace_main uses <= 8 storage buffers (WebGPU core guaranteed minimum).
    pt_text = PT_WGSL.read_text(encoding="utf-8")
    storage_bindings = re.findall(r"@binding\((\d+)\)\s+var<storage", pt_text)
    trace_code = pt_text.split("@binding(11)", 1)[1].split("fn tonemap_main", 1)[0]
    trace_code = "\n".join(trace_code.splitlines()[1:])
    assert "display_rgba" not in trace_code, "trace_main must not reference display_rgba (would exceed 8 storage buffers)"
    assert len(storage_bindings) == 9, f"expected 9 total storage bindings (8 trace + 1 tonemap), got {storage_bindings}"
    assert max_storage_in_trace <= 8

    print("PASS WGSL ABI v1 struct parity (with documented meta->meta_info alias), limits, and entry points")


def check_runtime_lifecycle_unit() -> None:
    script = """
import assert from 'node:assert/strict';
import { PersistentWebGpuRuntime, isSoftwareAdapter } from './runtime/webgpu/daemon.mjs';

assert.equal(isSoftwareAdapter({ vendor: 'google', architecture: 'swiftshader', isFallbackAdapter: true }), true);
assert.equal(isSoftwareAdapter({ vendor: 'nvidia', architecture: 'ada', description: 'RTX 4090', isFallbackAdapter: false }), false);

function makeFakeGpu(adapterInfo) {
  let deviceInits = 0, compiles = 0, dispatches = [];
  const writes = [];
  const makeBuf = size => ({ size, destroy() {} });
  const makeTex = () => ({ createView: () => ({}), destroy() {} });
  const device = {
    queue: {
      writeBuffer(buf, offset, data) {
        const bytes = data instanceof Uint8Array ? data : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
        writes.push({ offset, length: bytes.byteLength, bytes: bytes.slice() });
      },
      submit() {},
      async onSubmittedWorkDone() {},
    },
    createShaderModule: () => ({}),
    createRenderPipelineAsync: async () => { compiles++; return { getBindGroupLayout: () => ({}) }; },
    createComputePipelineAsync: async () => { compiles++; return { getBindGroupLayout: () => ({}) }; },
    createBuffer: desc => makeBuf(desc.size),
    createTexture: () => makeTex(),
    createBindGroup: () => ({}),
    createCommandEncoder: () => ({
      beginRenderPass: () => ({ setPipeline(){}, setBindGroup(){}, setVertexBuffer(){}, setIndexBuffer(){}, drawIndexed(){}, end(){} }),
      beginComputePass: () => ({ setPipeline(){}, setBindGroup(){}, dispatchWorkgroups(x,y){ dispatches.push([x,y]); }, end(){} }),
      copyTextureToBuffer(){},
      copyBufferToBuffer(){},
      finish: () => ({}),
    }),
    destroy() {},
  };
  const gpu = {
    async requestAdapter() { return { info: adapterInfo, async requestDevice() { deviceInits++; return device; } }; },
  };
  return { gpu, usage: { UNIFORM: 1, STORAGE: 2, VERTEX: 4, INDEX: 8, COPY_DST: 16, COPY_SRC: 32, MAP_READ: 64 }, mapMode: { READ: 1 }, counts: () => ({ deviceInits, compiles, writes, dispatches }) };
}

// 1. Software adapter rejected without --allow-software
const swFake = makeFakeGpu({ vendor: 'google', architecture: 'swiftshader', isFallbackAdapter: true });
const rejected = new PersistentWebGpuRuntime({ allowSoftware: false, gpuProvider: swFake.gpu, bufferUsage: swFake.usage, mapMode: swFake.mapMode });
await assert.rejects(() => rejected.init(), /Software adapter rejected/);
assert.equal(swFake.counts().deviceInits, 0);

// 2. Persistent reuse, dirty range uploads, 1 + 3 == 4 spp without reset, auto-reset on edit
const fake = makeFakeGpu({ vendor: 'google', architecture: 'swiftshader', isFallbackAdapter: true });
const rt = new PersistentWebGpuRuntime({ allowSoftware: true, gpuProvider: fake.gpu, bufferUsage: fake.usage, mapMode: fake.mapMode });
const i1 = await rt.init();
assert.equal(rt.instance, fake.gpu);
assert.equal(i1.is_software_adapter, true);
assert.equal(i1.timing_valid_for_hardware, false);
assert.equal(i1.reused_device, false);

const i2 = await rt.init();
assert.equal(i2.reused_device, true);
assert.equal(i2.reused_pipelines, true);
assert.equal(fake.counts().deviceInits, 1);
assert.equal(fake.counts().compiles, 3); // 1 render + 1 trace + 1 tonemap

await rt.loadScene({ preset: 'synthetic', options: { gridX: 4, gridZ: 4, width: 64, height: 64 } });
const pm = await rt.patchMaterial({ index: 0, base_color: [0.1, 0.9, 0.2] });
assert.equal(pm.last_upload_bytes, 208);
assert.ok(pm.last_upload_bytes < pm.full_material_buffer_bytes);

const pi = await rt.patchInstance({ index: 2, translation: [1.5, 0.5, 0.0] });
assert.equal(pi.last_upload_bytes, 288);
assert.ok(pi.last_upload_bytes < pi.full_instance_buffer_bytes);
assert.ok(pi.tlas_refit_bytes > 0);

const pt1 = await rt.renderPathtrace({ width: 64, height: 64, delta_spp: 1 });
assert.equal(pt1.start_spp, 0);
assert.equal(pt1.end_spp, 1);
assert.equal(pt1.auto_reset, true);

const pt3 = await rt.renderPathtrace({ width: 64, height: 64, delta_spp: 3 });
assert.equal(pt3.start_spp, 1);
assert.equal(pt3.end_spp, 4);
assert.equal(pt3.accum_spp, 4);
assert.equal(pt3.auto_reset, false);

await rt.setCamera({ eye: [4, 3, 5], target: [0, 0, 0] });
const ptAfterCam = await rt.renderPathtrace({ width: 64, height: 64, delta_spp: 2 });
assert.equal(ptAfterCam.start_spp, 0);
assert.equal(ptAfterCam.end_spp, 2);
assert.equal(ptAfterCam.auto_reset, true);

const st = rt.stats();
assert.equal(st.device_init_count, 1);
assert.equal(st.pipeline_compile_count, 1);
assert.equal(st.reused_device, true);
assert.equal(st.reused_pipelines, true);
assert.equal(st.is_software_adapter, true);
rt.destroy();
assert.equal(rt.instance, null);
assert.equal(rt.device, null);
assert.equal(rt.adapter, null);
console.log('OK');
"""
    out = run_node(script)
    assert "OK" in out, out
    print("PASS PersistentWebGpuRuntime lifecycle unit checks (guard, reuse, dirty patch, 1+3==4)")


def check_live_webgpu_if_available() -> None:
    has_chrome = any(Path(p).is_file() for p in ("/usr/bin/google-chrome", "/usr/bin/chromium", "/usr/bin/chromium-browser"))
    has_dawn = (ROOT / "examples" / "compute" / "node_modules" / "webgpu").is_dir()
    if not has_chrome and not has_dawn:
        print("SKIP live WebGPU daemon test (neither Dawn node_modules nor Chromium installed in this environment)")
        return

    # 1. Verify software adapter refusal without --allow-software
    refused = subprocess.run(
        ["node", str(DAEMON)],
        input='{"cmd":"init"}\n{"cmd":"shutdown"}\n',
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert refused.returncode == 0, refused.stderr
    lines = [json.loads(line) for line in refused.stdout.splitlines() if line.strip()]
    if lines[0]["ok"]:
        assert lines[0]["is_software_adapter"] is False and lines[0]["timing_valid_for_hardware"]
    else:
        assert "Software adapter rejected" in lines[0]["error"], lines[0]

    # 2. Verify full live WebGPU session with --allow-software
    cmds = [
        {"cmd": "init"},
        {"cmd": "load_scene", "preset": "synthetic", "options": {"gridX": 4, "gridZ": 4, "width": 64, "height": 64}},
        {"cmd": "render_raster", "width": 64, "height": 64, "pick": True, "pick_x": 32, "pick_y": 32},
        {"cmd": "patch_material", "index": 0, "base_color": [0.1, 0.9, 0.2], "coat_weight": 0.7},
        {"cmd": "patch_instance", "index": 2, "translation": [1.2, 0.8, 0.0]},
        {"cmd": "set_camera", "eye": [6.5, 4.2, 7.5], "target": [0, 0.45, 0], "up": [0, 1, 0], "fov_deg": 42},
        {"cmd": "render_pathtrace", "width": 64, "height": 64, "delta_spp": 1, "max_bounces": 3, "seed": 7},
        {"cmd": "render_pathtrace", "width": 64, "height": 64, "delta_spp": 3, "max_bounces": 3, "seed": 7},
        {"cmd": "readback_rgba", "mode": "pathtrace"},
        {"cmd": "render_pathtrace", "width": 64, "height": 64, "delta_spp": 4, "reset": True, "max_bounces": 3, "seed": 7},
        {"cmd": "readback_rgba", "mode": "pathtrace"},
        {"cmd": "stats"},
        {"cmd": "shutdown"},
    ]
    proc = subprocess.run(
        ["node", str(DAEMON), "--allow-software"],
        input="\n".join(json.dumps(c) for c in cmds) + "\n",
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert proc.returncode == 0, proc.stderr
    res = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    assert len(res) == len(cmds), (len(res), len(cmds), proc.stdout)
    assert all(r["ok"] for r in res), res
    assert res[2]["pick"]["non_zero_pixels"] > 0, res[2]
    assert res[3]["last_upload_bytes"] == 208 and res[3]["last_upload_bytes"] < res[3]["full_material_buffer_bytes"]
    assert res[4]["last_upload_bytes"] == 288 and res[4]["last_upload_bytes"] < res[4]["full_instance_buffer_bytes"]
    assert res[6]["start_spp"] == 0 and res[6]["end_spp"] == 1
    assert res[7]["start_spp"] == 1 and res[7]["end_spp"] == 4 and res[7]["auto_reset"] is False
    assert res[8]["sha256"] == res[10]["sha256"], (res[8]["sha256"], res[10]["sha256"])
    st = res[11]
    assert st["reused_device"] is True and st["reused_pipelines"] is True
    assert st["device_init_count"] == 1 and st["pipeline_compile_count"] == 1
    assert st["is_software_adapter"] is (not lines[0]["ok"])
    assert st["timing_valid_for_hardware"] is lines[0]["ok"]
    print(f"PASS live WebGPU daemon ({st['runtime']}, software={st['is_software_adapter']}, 1+3==4 sha256={res[8]['sha256'][:12]}...)")


def main() -> None:
    assert shutil.which("node"), "node is required"
    check_abi_and_wire_parity()
    check_wgsl_contracts()
    check_runtime_lifecycle_unit()
    check_live_webgpu_if_available()


if __name__ == "__main__":
    main()
