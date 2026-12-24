// Photoreal path integrator. Packet layout: studio/photo_gpu.hpp.
struct Batch { width: u32, first: u32, end: u32, pixelBase: u32, pixelEnd: u32 }
@group(0) @binding(0) var<storage, read> scene: array<u32>;
@group(0) @binding(1) var<uniform> batch: Batch;
@group(0) @binding(2) var<storage, read_write> sums: array<vec4f>;

const pi = 3.14159265359;
const tau = 2*pi;
const eps = .00007;
const far = 1e15;
const miss = 0xffffffffu;
const air = vec4f(0,0,0,1);
const NODE = 2u;
const NODE_COUNT = 3u;
const TRI = 4u;
const OBJECT = 5u;
const MATERIAL = 6u;
const TEXTURE = 7u;
const MAP = 8u;
const LIGHT = 9u;
const LIGHT_COUNT = 10u;
const LAYER = 11u;
const SOBOL = 12u;
const BOUNCES = 13u;
const MARBLE = 14u;
const ENV = 15u;
const EYE = 16u;
const FORWARD = 20u;
const RIGHT = 24u;
const UP = 28u;
const FLOOR = 32u;
const FRONT = 36u;
const FLOW = 40u;
const VAPOR = 44u;

fn scalar(i: u32) -> f32 { return bitcast<f32>(scene[i]); }
fn loadVec(i: u32) -> vec3f { return vec3f(scalar(i), scalar(i+1u), scalar(i+2u)); }
fn sq(x: f32) -> f32 { return x*x; }
fn p5(x: f32) -> f32 { return sq(sq(x))*x; }
fn bell(x: f32) -> f32 { return exp(-x*x); }
fn unit(v: vec3f) -> vec3f { return v*(1.0/max(sqrt(dot(v,v)),1e-15)); }
fn blend(a: f32, b: f32, t: f32) -> f32 { return a+(b-a)*t; }
fn blend3(a: vec3f, b: vec3f, t: f32) -> vec3f { return a+(b-a)*t; }
fn ease(a: f32, b: f32, x: f32) -> f32 {
  let t = saturate((x-a)/(b-a));
  return t*t*(3-2*t);
}
fn luma(v: vec3f) -> f32 { return dot(v,vec3f(.2126,.7152,.0722)); }
fn hash32(value: u32) -> u32 {
  var h = (value ^ (value >> 16u))*0x7feb352du;
  h = (h ^ (h >> 15u))*0x846ca68bu;
  return h ^ (h >> 16u);
}
fn u01(h: u32) -> f32 { return f32(h >> 8u)*(1.0/16777216.0); }
fn cameraSample(pixel: u32, step: u32, dim: u32) -> f32 {
  let stride = array<f32,4>(.754877666,.569840296,.414213562,.732050808);
  return fract(u01(hash32(pixel+0x9e3779b9u*dim))+(f32(step)+.5)*stride[dim]);
}
struct PathSamples { pixel: u32, row: u32, depth: u32 }
fn pathSamples(pixel: u32, step: u32, depth: u32) -> PathSamples {
  var row = step;
  if (depth != 0u) {
    let key = hash32(pixel+depth);
    row ^= (row >> 1u) & key;
    row ^= (row >> 2u) & (key >> 8u);
    row ^= (row >> 4u) & (key >> 16u);
    row ^= key >> 24u;
  }
  return PathSamples(pixel,row,depth);
}
fn sampleAt(s: PathSamples, dim: u32) -> f32 {
  let h = hash32(s.pixel+0x9e3779b9u*(dim+s.depth*10u));
  var q = scene[scene[SOBOL]+s.row*10u+dim-4u];
  q ^= (q >> 1u) & h;
  q ^= (q >> 2u) & (h*0x9e3779b9u);
  q ^= (q >> 4u) & (h*0x85ebca6bu);
  q ^= (q >> 8u) & (h*0xc2b2ae35u);
  return u01(q ^ hash32(h));
}

struct Field { value: f32, grad: vec3f }
fn corner(p: vec3i) -> f32 {
  let b = bitcast<vec3u>(p);
  return 2*u01(hash32(b.x*73856093u+b.y*19349663u+b.z*83492791u))-1;
}
fn field(p: vec3f) -> Field {
  let cell = vec3i(floor(p));
  let d = fract(p);
  let t = d*d*(3-2*d);
  let slope = d*(1-d)*6;
  let a = corner(cell);
  let b = corner(cell+vec3i(1,0,0));
  let c = corner(cell+vec3i(0,1,0));
  let e = corner(cell+vec3i(1,1,0));
  let f = corner(cell+vec3i(0,0,1));
  let g = corner(cell+vec3i(1,0,1));
  let h = corner(cell+vec3i(0,1,1));
  let l = corner(cell+vec3i(1,1,1));
  let ab = blend(a,b,t.x);
  let ce = blend(c,e,t.x);
  let fg = blend(f,g,t.x);
  let hl = blend(h,l,t.x);
  let base = blend(ab,ce,t.y);
  let top = blend(fg,hl,t.y);
  return Field(blend(base,top,t.z), slope*vec3f(
    blend(blend(b-a,e-c,t.y),blend(g-f,l-h,t.y),t.z),
    blend(ce-ab,hl-fg,t.z),top-base));
}
fn noise(p: vec3f) -> f32 { return field(p).value; }
fn turn(p: vec3f, a: f32) -> vec3f {
  let c = cos(a);
  let s = sin(a);
  return vec3f(c*p.x+s*p.z,p.y,c*p.z-s*p.x);
}

struct Ray { o: vec3f, d: vec3f }
struct Hit { t: f32, u: f32, v: f32, id: u32 }
fn intersect(ray: Ray, limit: f32, anyHit: bool) -> Hit {
  let inv = select(vec3f(-1),vec3f(1),bitcast<vec3u>(ray.d) < vec3u(0x80000000u)) /
            max(abs(ray.d),vec3f(1e-18));
  var hit = Hit(limit,0,0,miss);
  var i = 0u;
  while (i < scene[NODE_COUNT]) {
    let b = scene[NODE]+8u*i;
    let first = scene[b+3u];
    let count = scene[b+7u];
    let x = (loadVec(b)-ray.o)*inv;
    let y = (loadVec(b+4u)-ray.o)*inv;
    let lo = min(x,y);
    let hi = max(x,y);
    let enter = max(max(lo.x,lo.y),max(lo.z,0.0));
    let exitT = min(min(hi.x,hi.y),min(hi.z,hit.t));
    if (enter > exitT) { // Keep boxes at hit.t: they may hold a tied triangle.
      i = select(i+1u,first,count == 0u);
      continue;
    }
    i++;
    for (var j = first; j < first+count; j++) {
      let tri = scene[TRI]+36u*j;
      if (scene[tri+3u] == 2u) { continue; } // Kind::Air; CPU traces visible.
      let ab = loadVec(tri+4u);
      let ac = loadVec(tri+8u);
      let p = cross(ray.d,ac);
      let det = dot(ab,p);
      if (abs(det) < 1e-16) { continue; }
      let reciprocal = 1.0/det;
      let s = ray.o-loadVec(tri);
      let u = dot(s,p)*reciprocal;
      if (u < 0 || u > 1) { continue; }
      let q = cross(s,ab);
      let v = dot(ray.d,q)*reciprocal;
      if (v < 0 || u+v > 1) { continue; }
      let t = dot(ac,q)*reciprocal;
      // The lowest index wins a tie, whatever the visiting order.
      if (t > eps && (t < hit.t || (t == hit.t && hit.id != miss && j < hit.id))) {
        hit = Hit(t,u,v,j);
        if (anyHit) { return hit; }
      }
    }
  }
  return hit;
}

struct Ground { t: f32, n: vec3f }
fn validGround(ray: Ray, d: f32, current: f32, radius: f32, front: vec3f, curve: f32) -> bool {
  if (d <= eps || d >= current) { return false; }
  let p = ray.o+ray.d*d;
  if (curve != 0) {
    return abs(dot(p,cross(front,vec3f(0,1,0)))) <= radius && dot(p,front) <= radius;
  }
  return sq(p.x)+sq(p.z) <= sq(radius);
}
fn plane(ray: Ray) -> Ground {
  var hit = Ground(far,vec3f(0,1,0));
  let radius = scalar(FLOOR+3u);
  if (radius == 0) { return hit; }
  let front = loadVec(FRONT);
  let curve = scalar(FLOW);
  let x = -dot(ray.o,front)-scalar(FRONT+3u);
  let dx = -dot(ray.d,front);
  if (ray.o.y > 0 && ray.d.y < -1e-6) {
    let d = -ray.o.y/ray.d.y;
    if ((curve == 0 || x+d*dx <= 0) && validGround(ray,d,hit.t,radius,front,curve)) {
      hit.t = d;
    }
  }
  if (curve == 0) { return hit; }
  if (dx > 1e-6) {
    let d = (curve-x)/dx;
    if (ray.o.y+ray.d.y*d >= curve && validGround(ray,d,hit.t,radius,front,curve)) {
      hit = Ground(d,front);
    }
  }
  let y = ray.o.y-curve;
  let dy = ray.d.y;
  let a = sq(dx)+sq(dy);
  let b = x*dx+y*dy;
  let disc = sq(b)-a*(sq(x)+sq(y)-sq(curve));
  if (a > 1e-10 && disc >= 0) {
    let d = (sqrt(disc)-b)/a;
    let u = x+dx*d;
    let v = y+dy*d;
    if (u >= 0 && v <= 0 && validGround(ray,d,hit.t,radius,front,curve)) {
      hit = Ground(d,unit(front*u-vec3f(0,v,0)));
    }
  }
  return hit;
}

struct Ink { color: vec3f, metal: f32, rough: f32, ior: f32, aniso: f32, coat: f32 }
struct Surface { ink: Ink, n: vec3f }
fn loadInk(slot: u32) -> Ink {
  let i = scene[MATERIAL]+slot*8u;
  return Ink(loadVec(i),scalar(i+3u),scalar(i+4u),scalar(i+5u),scalar(i+6u),scalar(i+7u));
}
fn texel(id: u32, uv: vec2f) -> vec3f {
  let desc = scene[MAP]+id*4u;
  let base = scene[desc];
  let w = scene[desc+1u];
  let h = scene[desc+2u];
  let q = fract(uv)*vec2f(f32(w),f32(h))-.5;
  let i = u32(i32(floor(q.x))+i32(w)) % w;
  let j = u32(i32(floor(q.y))+i32(h)) % h;
  let next = (i+1u) % w;
  let row0 = base+4u*j*w;
  let row1 = base+4u*((j+1u)%h)*w;
  return blend3(blend3(loadVec(row0+4u*i),loadVec(row0+4u*next),fract(q.x)),
                blend3(loadVec(row1+4u*i),loadVec(row1+4u*next),fract(q.x)),fract(q.y));
}
fn applyTexture(slot: u32, ink: Ink, normal: vec3f, p: vec3f, axes: mat3x3f) -> Surface {
  let tx = scene[TEXTURE]+slot*16u;
  let u = loadVec(tx);
  let v = loadVec(tx+4u);
  let scale = scalar(tx+3u);
  let pattern = scene[tx+11u];
  let color = scene[tx+12u];
  let roughness = scene[tx+13u];
  let normalMap = scene[tx+14u];
  // Height is already baked into PhotoSet::relief before export.
  let uv = vec2f(.5+dot(p,u)/scale,.5-dot(p,v)/scale);
  var m = ink;
  var n = normal;
  if (color != 0u) { m.color *= texel(color,uv); }
  if (roughness != 0u) { m.rough = texel(roughness,uv).x; }
  if (normalMap != 0u) {
    let q = texel(normalMap,uv)*2-1;
    let a = axes*u;
    let t = unit(a-n*dot(a,n));
    if (dot(t,t) > .99) {
      var b = cross(n,t);
      if (dot(b,axes*v) < 0) { b = -b; }
      n = unit(t*q.x+b*q.y+n*max(.01,q.z));
    }
  }
  var bump = vec3f(0);
  switch pattern {
    case 1u: { // Wood
      let q = p*(50/scale);
      let drift = noise(q*vec3f(.03,.006,.03));
      let ring = (length(vec2f(q.x+74,q.z+41))+.035*q.y+4.2*drift+
                  .5*noise(q*vec3f(.16,.016,.16)))/3.1;
      let age = ring-floor(ring);
      let year = noise(vec3f(floor(ring)*.73,5,9));
      let late = ease(.12,.90,age)*(1-ease(.93,1,age));
      let fibre = noise(q*vec3f(1.3,.022,1.3))+.5*noise(q*vec3f(4.1,.07,4.1));
      let pore = field(q*vec3f(3.6,.11,3.6));
      let open = ease(.30,.72,pore.value);
      m.color *= clamp(1.06+.16*drift+.15*fibre-(.30+.16*year)*late-.34*open,.2,1.6);
      m.rough += .05*open-.03*late;
      bump = pore.grad*vec3f(.018,.001,.018);
    }
    case 2u: { // Brushed
      let grain = noise(p*vec3f(.03,9,9));
      let dull = noise(p*.26);
      m.rough += .045*grain+.024*dull;
      bump = field(p*vec3f(.11,10,10)).grad*vec3f(.0001,.0022,.0022);
    }
    case 3u: { // Glaze
      let f = field(p*1.6);
      bump = f.grad*.006;
      m.rough += f.value*.02;
    }
    case 4u: { // Foam
      let r = length(p.xz);
      let q = turn(p,.85*exp(-r*.08)+.22*noise(p*.13));
      let fine = field(p*7.5);
      let mottling = .50*noise(q*.26)+.24*noise(q*.67)+.13*noise(p*2.3)+.11*fine.value;
      let edge = ease(22,26,r);
      let center = 1-ease(1,4,r);
      let hue = saturate(.56+.70*mottling-.42*edge-.6*center);
      m.color *= blend3(vec3f(.24,.11,.05),vec3f(1.25,1.56,1.3),hue);
      m.rough = blend(.14,.42,hue);
      bump = fine.grad*.031+field(q*.88).grad*.034;
    }
    case 5u: { // Liquid
      let f = field(p*vec3f(2.9,.38,2.9));
      bump = f.grad*.042;
      m.color *= 1+.53*f.value;
    }
    case 6u: { // Weave
      let x = 6.28318530718*dot(u,p)/scale;
      let y = 6.28318530718*dot(v,p)/scale;
      let over = .5+.5*cos(x)*cos(y);
      let thread = blend(cos(2*x),cos(2*y),over);
      m.color *= .85+.13*thread+.055*noise(p*3);
      m.rough += .06*thread;
      bump = u*(.19*(1-over)*sin(2*x))+v*(.19*over*sin(2*y));
    }
    case 7u: { // Peel
      let pores = field(p*3.1);
      m.color *= 1+.23*noise(p*.54)+.085*pores.value;
      m.rough += .095*pores.value;
      bump = pores.grad*.042;
    }
    default: {}
  }
  m.color = min(m.color,vec3f(1));
  m.rough = saturate(m.rough);
  return Surface(m,unit(n+axes*bump));
}
fn floorInk(p: vec3f, normal: vec3f) -> Surface {
  var color = loadVec(FLOOR);
  var n = normal;
  if (scene[MARBLE] != 0u) {
    let q = p*1.45;
    let vein = q.x+.61*q.z+.67*noise(q)+.28*noise(q*3.6)+.09*noise(q*11)+.024*noise(q*48);
    let line = abs(fract(vein*.36)-.5);
    color *= 1-.32*bell(line/.032)-.32*bell(line/.006)+.09*noise(q*2)+.03*noise(q*28);
    n = unit(n+field(q*57).grad*.004);
  }
  return Surface(Ink(min(color,vec3f(1)),0,scalar(FLOW+1u),1,0,0),n);
}

struct BSDF {
  basis: mat3x3f, albedo: vec3f, f0: vec3f, wo: vec3f,
  ax: f32, ay: f32, spec: f32, skin: f32,
}
struct Scatter { value: vec3f, pdf: f32 }
fn fresnel(f0: vec3f, c: f32) -> vec3f { return f0+(1-f0)*p5(1-saturate(c)); }
fn makeBSDF(n: vec3f, axis: vec3f, view: vec3f, m: Ink) -> BSDF {
  var t = unit(axis-n*dot(axis,n));
  if (dot(t,t) < .99) {
    t = unit(select(vec3f(0,-n.z,n.y),vec3f(-n.y,n.x,0),abs(n.z)<.95));
  }
  let basis = mat3x3f(t,cross(n,t),n);
  let wo = transpose(basis)*view;
  let aspect = sqrt(1-.9*m.aniso);
  let alpha = max(.001,sq(blend(m.rough,min(m.rough,.105),m.coat)));
  let skin = .04+.025*m.coat;
  let f0 = blend3(vec3f(skin),m.color,m.metal);
  let albedo = m.color*(1-m.metal);
  let spec = select(clamp(luma(fresnel(f0,wo.z))/(.01+luma(albedo)),.12,.9),1.0,m.metal == 1);
  return BSDF(basis,albedo,f0,wo,alpha/aspect,alpha*aspect,spec,skin);
}
fn smith(b: BSDF, d: vec3f) -> f32 {
  return 2*d.z/(d.z+sqrt(sq(b.ax*d.x)+sq(b.ay*d.y)+sq(d.z)));
}
fn layerEntry(i: u32, skin: f32) -> f32 {
  let index = scene[LAYER]+i*2u;
  return skin*scalar(index)+(1-skin)*scalar(index+1u);
}
fn rho(c: f32, y: u32, v: f32, skin: f32) -> f32 {
  let u = 32*saturate(c);
  let x = min(u32(u),31u);
  let a = y*33u+x;
  let k = u-f32(x);
  return blend(blend(layerEntry(a,skin),layerEntry(a+1u,skin),k),
               blend(layerEntry(a+33u,skin),layerEntry(a+34u,skin),k),v);
}
fn diffuse(b: BSDF, wi: vec3f) -> vec3f {
  if (b.spec == 1) { return vec3f(0); }
  let v = 32*saturate(sqrt(sqrt(b.ax*b.ay)));
  let y = min(u32(v),31u);
  let k = v-f32(y);
  let i = 1089u+y;
  let avg = blend(layerEntry(i,b.skin),layerEntry(i+1u,b.skin),k);
  return b.albedo*((1-rho(wi.z,y,k,b.skin))*(1-rho(b.wo.z,y,k,b.skin)))/(1-avg);
}
fn evalBSDF(b: BSDF, direction: vec3f) -> Scatter {
  let wi = transpose(b.basis)*direction;
  if (wi.z <= 0 || b.wo.z <= 0) { return Scatter(vec3f(0),0); }
  let h = unit(wi+b.wo);
  let ggx = 1/(pi*b.ax*b.ay*sq(sq(h.x/b.ax)+sq(h.y/b.ay)+sq(h.z)));
  let p = ggx*smith(b,b.wo)/max(4*b.wo.z,1e-8);
  let f = fresnel(b.f0,dot(b.wo,h));
  return Scatter(f*(p*smith(b,wi))+diffuse(b,wi)*(wi.z/pi),b.spec*p+(1-b.spec)*wi.z/pi);
}
// Built-in trig accuracy varies by driver. A small direction error can
// choose another occluder or HDR texel. Sampling angles are bounded by
// 3*pi (including panorama rotation); not for arbitrary texture phases.
// Range reduce by pi/2 (split into two floats) before evaluating on [-pi/4, pi/4].
fn circle(a: f32) -> vec2f {
  let k = round(a * .6366197723675814);
  let x = (a - k*1.5703125) - k*.00048382679489661923;
  let t = x*x;
  let s = x+x*t*(-.16666666666666666+t*(.008333333333333333+t*(-.0001984126984126984+t*.000002755731922398589)));
  let c = 1+t*(-.5+t*(.041666666666666664+t*(-.001388888888888889+t*(.0000248015873015873-t*.000000275573192239859))));
  let q = i32(k) & 3;
  let v = select(vec2f(c,s),vec2f(-s,c),(q & 1) != 0);
  return select(v,-v,q >= 2);
}

fn sampleBSDF(b: BSDF, choice: f32, u: f32, v: f32) -> vec3f {
  let r = sqrt(u);
  let disk = circle(tau*v);
  let x = r*disk.x;
  var y = r*disk.y;
  if (choice >= b.spec) { return b.basis*vec3f(x,y,sqrt(max(0,1-u))); }
  let view = unit(vec3f(b.ax*b.wo.x,b.ay*b.wo.y,b.wo.z));
  let a = select(vec3f(1,0,0),unit(vec3f(-view.y,view.x,0)),view.z < .999999);
  let c = cross(view,a);
  y = blend(sqrt(max(0,1-x*x)),y,.5*(1+view.z));
  let h = a*x+c*y+view*sqrt(max(0,1-x*x-y*y));
  return b.basis*reflect(-b.wo,unit(vec3f(b.ax*h.x,b.ay*h.y,max(0,h.z))));
}

struct Panel { p: vec3f, width: f32, x: vec3f, height: f32, y: vec3f, n: vec3f, rgb: vec3f }
fn panel(i: u32) -> Panel {
  let j = scene[LIGHT]+i*20u;
  return Panel(loadVec(j),scalar(j+3u),loadVec(j+4u),scalar(j+7u),loadVec(j+8u),loadVec(j+12u),loadVec(j+16u));
}
struct Emitter { t: f32, pdf: f32, id: u32 }
fn emitter(ray: Ray, limit: f32) -> Emitter {
  var hit = Emitter(limit,0,miss);
  for (var i = 0u; i < scene[LIGHT_COUNT]; i++) {
    let b = panel(i);
    let c = -dot(ray.d,b.n);
    if (c < 1e-6) { continue; }
    let dist = dot(ray.o-b.p,b.n)/c;
    if (dist < eps || dist >= hit.t) { continue; }
    let p = ray.o+ray.d*dist-b.p;
    if (abs(dot(p,b.x)) > b.width*.5 || abs(dot(p,b.y)) > b.height*.5) { continue; }
    hit = Emitter(dist,sq(dist)/(c*b.width*b.height*f32(scene[LIGHT_COUNT])),i);
  }
  return hit;
}
struct Sky { value: vec3f, pdf: f32 }
fn skyTexel(texels: u32, x: u32, y: i32) -> vec3f {
  let row = u32(clamp(y,0,i32(scene[scene[ENV]+1u])-1));
  return loadVec(texels+4u*(row*scene[scene[ENV]]+x));
}
fn sky(d: vec3f) -> Sky {
  let gain = scalar(UP+3u);
  let e = scene[ENV];
  if (e == 0u) { return Sky(vec3f(.16*gain),0); }
  let w = scene[e];
  let h = scene[e+1u];
  let texels = e+5u+h+w*h;
  let x = fract((atan2(d.x,d.z)-scalar(e+2u))/tau+.5)*f32(w);
  let y = acos(clamp(d.y,-1,1))*f32(h)/pi;
  let pdf = scalar(texels+4u*(min(u32(y),h-1u)*w+min(u32(x),w-1u))+3u);
  let i = u32(i32(floor(x-.5))+i32(w)) % w;
  let j = (i+1u) % w;
  let r = i32(floor(y-.5));
  let k = fract(x-.5);
  return Sky(gain*blend3(blend3(skyTexel(texels,i,r),skyTexel(texels,j,r),k),
                         blend3(skyTexel(texels,i,r+1),skyTexel(texels,j,r+1),k),fract(y-.5)),pdf);
}
fn sampleSky(u: f32, v: f32, w: f32) -> vec4f {
  let e = scene[ENV];
  let width = scene[e];
  let height = scene[e+1u];
  let cdf = e+5u+height;
  let q = min(u32(u*16777216.0),16777215u);
  var lo = 0u;
  var hi = width*height-1u;
  while (lo < hi) {
    let middle = (lo+hi)/2u;
    if (scene[cdf+middle] > q) { hi = middle; } else { lo = middle+1u; }
  }
  let y = lo/width;
  let phi = ((f32(lo%width)+v)/f32(width)-.5)*tau+scalar(e+2u);
  let c = blend(scalar(e+4u+y),scalar(e+5u+y),w);
  let s = sqrt(max(0,1-c*c));
  let azimuth = circle(phi);
  return vec4f(s*azimuth.y,c,s*azimuth.x,scalar(cdf+width*height+4u*lo+3u));
}
fn mis(p: f32, q: f32) -> f32 { return sq(p)/(sq(p)+sq(q)+1e-30); }
fn directSky(o: vec3f, g: vec3f, bsdf: BSDF, s: PathSamples) -> vec3f {
  if (scene[ENV] == 0u || scalar(UP+3u) <= 0) { return vec3f(0); }
  let e = sampleSky(sampleAt(s,7u),sampleAt(s,8u),sampleAt(s,9u));
  if (dot(e.xyz,g) <= 0 || e.w <= 0) { return vec3f(0); }
  let f = evalBSDF(bsdf,e.xyz);
  if (f.pdf <= 0) { return vec3f(0); }
  let shadow = Ray(o,e.xyz);
  if (plane(shadow).t < 1e14 || intersect(shadow,1e14,true).id != miss ||
      emitter(shadow,1e14).id != miss) { return vec3f(0); }
  return sky(e.xyz).value*f.value*(mis(e.w,f.pdf)/e.w);
}
fn directPanel(o: vec3f, g: vec3f, bsdf: BSDF, s: PathSamples) -> vec3f {
  let n = scene[LIGHT_COUNT];
  if (n == 0u) { return vec3f(0); }
  let b = panel(min(u32(sampleAt(s,4u)*f32(n)),n-1u));
  let delta = b.p+b.x*((sampleAt(s,5u)-.5)*b.width)+b.y*((sampleAt(s,6u)-.5)*b.height)-o;
  let t = length(delta);
  let d = unit(delta);
  let c = -dot(b.n,d);
  if (c <= 1e-6 || dot(d,g) <= 0) { return vec3f(0); }
  let pdf = sq(t)/(b.width*b.height*c*f32(n));
  let f = evalBSDF(bsdf,d);
  if (pdf <= 0 || f.pdf <= 0) { return vec3f(0); }
  let shadow = Ray(o,d);
  if (plane(shadow).t < t || intersect(shadow,t,true).id != miss || emitter(shadow,t-eps).id != miss) {
    return vec3f(0);
  }
  return b.rgb*f.value*(mis(pdf,f.pdf)/pdf);
}
fn dielectric(d: vec3f, n: vec3f, a: f32, b: f32) -> vec4f {
  if (a == b) { return vec4f(d,0); }
  let ci = saturate(-dot(d,n));
  let eta = a/b;
  let k = 1-sq(eta)*(1-sq(ci));
  if (k <= 0) { return vec4f(0,0,0,1); }
  let ct = sqrt(k);
  let rs = (a*ci-b*ct)/(a*ci+b*ct);
  let rp = (a*ct-b*ci)/(a*ct+b*ci);
  return vec4f(unit(d*eta+n*(eta*ci-ct)),saturate(.5*(sq(rs)+sq(rp))));
}
fn plume(ray: Ray, hit: f32, background: vec3f) -> vec3f {
  let density = scalar(FLOW+2u);
  if (density == 0) { return background; }
  let seconds = scalar(FLOW+3u);
  let height = scalar(VAPOR+3u);
  let delta = (ray.o-loadVec(VAPOR))/height-vec3f(0,.5,0);
  let mid = -dot(delta,ray.d);
  let closest = delta+ray.d*mid;
  let reach = .43-dot(closest,closest);
  if (reach <= 0) { return background; }
  let lo = max(0,mid-sqrt(reach));
  let hi = min(hit/height,mid+sqrt(reach));
  if (hi <= lo) { return background; }
  let stride = (hi-lo)/24;
  var depth = 0.0;
  for (var i = 0u; i < 24u; i++) {
    var p = delta+ray.d*(lo+(f32(i)+.5)*stride)+vec3f(0,.5,0);
    let y = p.y;
    if (y <= 0 || y >= 1) { continue; }
    let drift = y-.46*seconds;
    p.x -= .13*y*sin(7*drift+seconds);
    p.z += .08*y*cos(9*drift);
    let radius = .16+.08*y;
    let d2 = dot(p.xz,p.xz)/sq(radius);
    if (d2 > 4) { continue; }
    let q = vec3f(p.x,drift,p.z)*vec3f(10,3.5,10);
    let n = noise(q)+.4*noise(q*2.4);
    let envelope = ease(0,.13,y)*ease(1,.18,y)*ease(4,2,d2);
    depth += envelope*exp(-d2)*sq(saturate(.48+n));
  }
  return blend3(background,vec3f(.84,.9,.98),1-exp(-depth*stride*density));
}
fn trace(primary: Ray, pixel: u32, step: u32) -> vec3f {
  var ray = primary;
  var result = vec3f(0);
  var weight = vec3f(1);
  var prev = 0.0;
  var first = f32(far);
  var medium = air;
  for (var depth = 0u; depth <= scene[BOUNCES]; depth++) {
    let s = pathSamples(pixel,step,depth);
    let ground = plane(ray);
    let h = intersect(ray,ground.t,false);
    let light = emitter(ray,min(h.t,ground.t));
    let t = light.t;
    if (depth == 0u) { first = t; }
    if (light.id != miss || t >= 1e14) {
      var seen = Sky(vec3f(0),light.pdf);
      if (light.id != miss) { seen.value = panel(light.id).rgb; } else { seen = sky(ray.d); }
      result += weight*seen.value*select(1.0,mis(prev,seen.pdf),prev > 0);
      break;
    }
    if (depth == scene[BOUNCES]) { break; }
    weight *= exp(-medium.xyz*t);
    let p = ray.o+ray.d*t;
    var g = ground.n;
    var axis = vec3f(1,0,0);
    var surface: Surface;
    if (h.id == miss) {
      surface = floorInk(p,g);
    } else {
      let j = scene[TRI]+36u*h.id;
      let w = 1-h.u-h.v;
      let obj = u32(scalar(j+15u)*w+scalar(j+19u)*h.u+scalar(j+23u)*h.v+.5);
      let o = scene[OBJECT]+obj*16u;
      let slot = scene[o+3u];
      let m = loadInk(slot);
      let ng = cross(loadVec(j+4u),loadVec(j+8u));
      g = unit(ng);
      let front = dot(g,ray.d) < 0;
      if (!front) { g = -g; }
      var nn = loadVec(j+12u)*w+loadVec(j+16u)*h.u+loadVec(j+20u)*h.v;
      if (dot(nn,nn) < 1e-8) { nn = ng; }
      var n = unit(nn);
      if (dot(n,g) < 0) { n = -n; }
      if (m.ior > 1) {
        if (dot(n,ray.d) >= 0) { n = g; }
        let next = select(air,vec4f((1-m.color)*2,m.ior),front);
        var split = dielectric(ray.d,n,medium.w,next.w);
        if (dot(split.xyz,g) > 0) { split = dielectric(ray.d,g,medium.w,next.w); }
        if (sampleAt(s,12u) < split.w) {
          let d = reflect(ray.d,n);
          ray = Ray(p+g*(2*eps),select(reflect(ray.d,g),d,dot(d,g) > 0));
        } else {
          ray = Ray(p-g*(2*eps),split.xyz);
          medium = next;
        }
        prev = 0;
        continue;
      }
      axis = loadVec(o+4u);
      let axes = mat3x3f(axis,loadVec(o+8u),loadVec(o+12u));
      let local = loadVec(j+24u)*w+loadVec(j+28u)*h.u+loadVec(j+32u)*h.v;
      surface = applyTexture(slot,m,n,local,axes);
    }
    var n = surface.n;
    if (dot(n,ray.d) > -.0001 || dot(n,g) < .15) { n = g; }
    let bsdf = makeBSDF(n,axis,-ray.d,surface.ink);
    let origin = p+g*(2*eps);
    result += weight*(directPanel(origin,g,bsdf,s)+directSky(origin,g,bsdf,s));
    let d = sampleBSDF(bsdf,sampleAt(s,10u),sampleAt(s,11u),sampleAt(s,12u));
    if (dot(g,d) <= 0) { break; }
    let f = evalBSDF(bsdf,d);
    if (f.pdf <= 1e-12) { break; }
    prev = f.pdf;
    weight *= f.value/prev;
    ray = Ray(origin,unit(d));
    if (depth >= 3u) {
      let survive = clamp(max(weight.x,max(weight.y,weight.z)),.1,.95);
      if (sampleAt(s,13u) >= survive) { break; }
      weight *= 1.0/survive;
    }
  }
  return plume(primary,first,result);
}
fn camera(index: u32, pixel: u32, step: u32) -> Ray {
  let width = batch.width;
  let u = (f32(index%width)+cameraSample(pixel,step,0u))/f32(width);
  let v = (f32(index/width)+cameraSample(pixel,step,1u))/f32(width);
  let right = loadVec(RIGHT);
  let up = loadVec(UP);
  var offset = vec3f(0);
  let aperture = scalar(EYE+3u);
  if (aperture > 0) {
    let r = aperture*sqrt(cameraSample(pixel,step,2u));
    let phi = tau*cameraSample(pixel,step,3u);
    let lens = circle(phi);
    offset = (right*lens.x+up*lens.y)*r;
  }
  let film = (right*(2*u-1)+up*(1-2*v))*scalar(FORWARD+3u);
  return Ray(loadVec(EYE)+offset,unit(loadVec(FORWARD)+film-offset));
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let index = batch.pixelBase+id.x;
  if (index >= batch.pixelEnd) { return; }
  let pixel = hash32(index);
  var total = vec4f(0);
  if (batch.first != 0u) { total = sums[index]; }
  for (var step = batch.first; step < batch.end; step++) {
    let rgb = min(trace(camera(index,pixel,step),pixel,step),vec3f(10));
    total += vec4f(rgb,sq(luma(rgb)));
  }
  sums[index] = total;
}
