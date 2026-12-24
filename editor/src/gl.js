// WebGL2 fallback viewport for browsers without a WebGPU adapter. It ports the
// OpenPBR lobes of runtime/webgpu/pbr_raster.wgsl (base, metal, rough, coat,
// sheen, emission, studio environment, ACES) so orbiting stays interactive while
// the live Studio worker supplies the reference framebuffer.
import { trs, viewMatrix, perspective, norm } from './math.js';

const VS = `#version 300 es
precision highp float;
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNrm;
uniform mat4 uModel;
uniform mat4 uVP;
out vec3 vW;
out vec3 vN;
void main() {
  vec4 w = uModel * vec4(aPos, 1.0);
  vW = w.xyz;
  vN = transpose(inverse(mat3(uModel))) * aNrm;
  gl_Position = uVP * w;
}`;

const FS = `#version 300 es
precision highp float;
in vec3 vW;
in vec3 vN;
uniform vec3 uEye;
uniform vec4 uBase;      // rgb, metalness
uniform vec4 uSpec;      // roughness, ior, coat, coat_rough
uniform vec4 uSheen;     // sheen, emission, transmission, thin_film
uniform vec3 uTint;      // selection tint (0 when unselected)
uniform vec3 uLightDir[3];
uniform vec3 uLightRad[3];
out vec4 outColor;
const float PI = 3.14159265359;
vec3 fresnel(float c, vec3 f0) { return f0 + (1.0 - f0) * pow(clamp(1.0 - c, 0.0, 1.0), 5.0); }
float dggx(float ndh, float a) { float a2 = a * a; float d = ndh * ndh * (a2 - 1.0) + 1.0; return a2 / max(PI * d * d, 1e-7); }
float gsmith(float ndv, float ndl, float a) { float a2 = a * a; float gv = ndl * sqrt(ndv * ndv * (1.0 - a2) + a2); float gl = ndv * sqrt(ndl * ndl * (1.0 - a2) + a2); return 0.5 / max(gv + gl, 1e-6); }
float charlie(float ndh, float r) { r = clamp(r, 0.04, 1.0); float inv = 1.0 / r; float s2 = max(1.0 - ndh * ndh, 0.0); return (2.0 + inv) * pow(s2, inv * 0.5) / (2.0 * PI); }
vec3 env(vec3 d, float rough) {
  d = normalize(d);
  float hz = smoothstep(-0.35, 0.65, d.y);
  vec3 sky = mix(vec3(0.035, 0.042, 0.058), vec3(0.24, 0.27, 0.33), hz);
  float a = pow(max(dot(d, normalize(vec3(-0.55, 0.62, 0.56))), 0.0), mix(18.0, 2.0, rough));
  float b = pow(max(dot(d, normalize(vec3(0.68, 0.35, -0.64))), 0.0), mix(14.0, 2.0, rough));
  return sky + vec3(1.35, 1.28, 1.18) * a + vec3(0.42, 0.55, 0.78) * b;
}
vec3 aces(vec3 x) { return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0); }
vec3 srgb(vec3 c) { return mix(1.055 * pow(max(c, 0.0), vec3(1.0 / 2.4)) - 0.055, c * 12.92, vec3(lessThan(c, vec3(0.0031308)))); }
void main() {
  vec3 n = normalize(vN);
  vec3 v = normalize(uEye - vW);
  if (dot(n, v) < 0.0) n = -n;
  float ndv = max(dot(n, v), 1e-4);
  vec3 base = uBase.rgb;
  float metal = clamp(uBase.a, 0.0, 1.0);
  float rough = clamp(uSpec.x, 0.04, 1.0);
  float alpha = rough * rough;
  float ior = max(uSpec.y, 1.01);
  float f0d = pow((ior - 1.0) / (ior + 1.0), 2.0);
  vec3 f0 = mix(vec3(f0d), base, metal);
  float trans = clamp(uSheen.z, 0.0, 1.0);
  vec3 diffAlb = base * (1.0 - metal) * (1.0 - 0.85 * trans);
  float coatW = clamp(uSpec.z, 0.0, 1.0);
  float coatA = max(uSpec.w, 0.03); coatA *= coatA;
  float sheenW = clamp(uSheen.x, 0.0, 1.0);
  vec3 rad = base * uSheen.y;
  for (int i = 0; i < 3; i++) {
    vec3 l = normalize(uLightDir[i]);
    float ndl = max(dot(n, l), 0.0);
    if (ndl <= 0.0) continue;
    vec3 h = normalize(v + l);
    float ndh = max(dot(n, h), 0.0);
    float vdh = max(dot(v, h), 0.0);
    vec3 F = fresnel(vdh, f0);
    vec3 brdf = (1.0 - F) * diffAlb / PI + dggx(ndh, alpha) * gsmith(ndv, ndl, alpha) * F;
    if (sheenW > 0.0) brdf += vec3(sheenW * charlie(ndh, 0.3) * 0.25);
    if (coatW > 0.0) {
      vec3 fc = fresnel(vdh, vec3(0.04)) * coatW;
      brdf = brdf * (1.0 - fc) + dggx(ndh, coatA) * gsmith(ndv, ndl, coatA) * fc;
    }
    rad += brdf * uLightRad[i] * ndl;
  }
  vec3 r = reflect(-v, n);
  vec3 fe = fresnel(ndv, f0);
  vec3 ibl = env(n, 0.9) * diffAlb * (1.0 - fe) * 0.32 + env(r, rough) * fe * (1.0 - rough * 0.45);
  if (coatW > 0.0) { vec3 fc = fresnel(ndv, vec3(0.04)) * coatW; ibl = ibl * (1.0 - fc) + env(r, uSpec.w) * fc; }
  if (uSheen.w > 0.0) ibl += env(r, 0.2) * uSheen.w * 0.25 * vec3(0.4, 0.9, 1.0);
  rad += ibl;
  vec3 col = srgb(aces(rad));
  col = mix(col, vec3(0.30, 0.71, 1.0), length(uTint) > 0.0 ? 0.22 : 0.0);
  outColor = vec4(col, 1.0);
}`;

const ID_FS = `#version 300 es
precision highp float;
uniform vec4 uId;
out vec4 outColor;
void main() { outColor = uId; }`;

function compile(gl, type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s) || 'shader compile failed');
  return s;
}
function program(gl, vs, fs) {
  const p = gl.createProgram();
  gl.attachShader(p, compile(gl, gl.VERTEX_SHADER, vs));
  gl.attachShader(p, compile(gl, gl.FRAGMENT_SHADER, fs));
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p) || 'link failed');
  const u = {};
  const n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
  for (let i = 0; i < n; i++) {
    const info = gl.getActiveUniform(p, i);
    const name = info.name.replace(/\[0\]$/, '');
    u[name] = gl.getUniformLocation(p, info.name);
  }
  return { p, u };
}

export class GlRenderer {
  constructor(canvas) {
    const gl = canvas.getContext('webgl2', { antialias: true, alpha: false, preserveDrawingBuffer: true, powerPreference: 'high-performance' });
    if (!gl) throw new Error('WebGL2 is not available');
    this.canvas = canvas;
    this.gl = gl;
    this.shade = program(gl, VS, FS);
    this.ids = program(gl, VS, ID_FS);
    this.vaos = new Map();
    this.objects = [];
    this.materials = [];
    this.idFbo = null;
    this.frameMs = 0;
    const dbg = gl.getExtension('WEBGL_debug_renderer_info');
    this.label = dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : 'WebGL2';
    this.lights = [
      { d: norm([-0.55, 0.78, 0.42]), r: [2.7, 2.6, 2.45] },
      { d: norm([0.7, 0.35, -0.3]), r: [0.75, 0.85, 1.0] },
      { d: norm([0.1, 0.5, -0.9]), r: [1.1, 1.1, 1.2] },
    ];
  }

  setMeshes(meshes) {
    const gl = this.gl;
    for (const [key, m] of this.vaos) {
      if (meshes.has(key)) continue;
      gl.deleteVertexArray(m.vao);
      for (const buffer of m.buffers) gl.deleteBuffer(buffer);
      this.vaos.delete(key);
    }
    for (const [key, m] of meshes) {
      if (this.vaos.has(key)) continue;
      const vao = gl.createVertexArray();
      gl.bindVertexArray(vao);
      const pb = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, pb);
      gl.bufferData(gl.ARRAY_BUFFER, m.positions, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
      const nb = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, nb);
      gl.bufferData(gl.ARRAY_BUFFER, m.normals, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);
      const ib = gl.createBuffer();
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ib);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, m.indices, gl.STATIC_DRAW);
      gl.bindVertexArray(null);
      this.vaos.set(key, { vao, buffers: [pb, nb, ib], count: m.indices.length });
    }
  }

  setScene(objects, materials) {
    this.objects = objects.map(o => ({ ...o, model: trs(o.pos, o.quat, o.scale.map(c => c * o.unit)) }));
    this.materials = materials;
  }

  #resize(w, h) {
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
  }

  #vp(cam, w, h) {
    const d = Math.hypot(...cam.eye.map((c, i) => c - cam.target[i]));
    const near = Math.max(0.05, d * 0.01), far = d * 50 + 10;
    const v = viewMatrix(cam.eye, cam.target);
    const p = perspective(cam.fov, w / Math.max(1, h), near, far);
    const out = new Float32Array(16);
    for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
      let s = 0;
      for (let k = 0; k < 4; k++) s += p[k * 4 + r] * v[c * 4 + k];
      out[c * 4 + r] = s;
    }
    return out;
  }

  render(cam, w, h, selected) {
    const t0 = performance.now();
    const gl = this.gl;
    this.#resize(w, h);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, w, h);
    gl.clearColor(0.07, 0.08, 0.095, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.disable(gl.CULL_FACE);
    const { p, u } = this.shade;
    gl.useProgram(p);
    gl.uniformMatrix4fv(u.uVP, false, this.#vp(cam, w, h));
    gl.uniform3fv(u.uEye, cam.eye);
    gl.uniform3fv(u.uLightDir, this.lights.flatMap(l => l.d));
    gl.uniform3fv(u.uLightRad, this.lights.flatMap(l => l.r));
    for (const o of this.objects) {
      if (!o.visible) continue;
      const mesh = this.vaos.get(o.shape);
      if (!mesh) continue;
      const m = this.materials[o.matSlot] || this.materials[0];
      gl.uniformMatrix4fv(u.uModel, false, o.model);
      gl.uniform4f(u.uBase, m.base_color[0], m.base_color[1], m.base_color[2], m.metalness);
      gl.uniform4f(u.uSpec, m.specular_roughness, m.specular_ior, m.coat_weight, m.coat_roughness);
      gl.uniform4f(u.uSheen, m.sheen_weight, m.emission_luminance, m.transmission_weight, m.thin_film_weight);
      gl.uniform3f(u.uTint, selected.has(o.id) ? 1 : 0, 0, 0);
      gl.bindVertexArray(mesh.vao);
      gl.drawElements(gl.TRIANGLES, mesh.count, gl.UNSIGNED_INT, 0);
    }
    gl.bindVertexArray(null);
    this.frameMs = performance.now() - t0;
    this.lastCam = { cam, w, h };
    return { mode: 'raster', ms: this.frameMs };
  }

  // Instance id at device pixel (x, y) from an offscreen id pass. 0 means background.
  pickAt(x, y) {
    if (!this.lastCam) return 0;
    const gl = this.gl;
    const { cam, w, h } = this.lastCam;
    if (!this.idFbo || this.idW !== w || this.idH !== h) {
      if (this.idFbo) { gl.deleteFramebuffer(this.idFbo); gl.deleteTexture(this.idTex); gl.deleteRenderbuffer(this.idDepth); }
      this.idFbo = gl.createFramebuffer();
      this.idTex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, this.idTex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      this.idDepth = gl.createRenderbuffer();
      gl.bindRenderbuffer(gl.RENDERBUFFER, this.idDepth);
      gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, w, h);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.idFbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.idTex, 0);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, this.idDepth);
      this.idW = w; this.idH = h;
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.idFbo);
    gl.viewport(0, 0, w, h);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    const { p, u } = this.ids;
    gl.useProgram(p);
    gl.uniformMatrix4fv(u.uVP, false, this.#vp(cam, w, h));
    for (const o of this.objects) {
      if (!o.visible) continue;
      const mesh = this.vaos.get(o.shape);
      if (!mesh) continue;
      gl.uniformMatrix4fv(u.uModel, false, o.model);
      gl.uniform4f(u.uId, (o.id & 255) / 255, ((o.id >> 8) & 255) / 255, ((o.id >> 16) & 255) / 255, 1);
      gl.bindVertexArray(mesh.vao);
      gl.drawElements(gl.TRIANGLES, mesh.count, gl.UNSIGNED_INT, 0);
    }
    gl.bindVertexArray(null);
    const px = new Uint8Array(4);
    gl.readPixels(Math.max(0, Math.min(w - 1, x)), Math.max(0, Math.min(h - 1, h - 1 - y)), 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    return px[3] ? px[0] | (px[1] << 8) | (px[2] << 16) : 0;
  }
}
