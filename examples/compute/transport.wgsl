// Shared one-split transport for Atelier and Studio.
fn objectSpace(v: vec3f) -> vec3f { return v; }
fn bell(x: f32) -> f32 { return exp(-x*x); }

fn corner(p: vec3i) -> f32 {
  let b = vec3u(p);
  let h = hash32(b.x*73856093u + b.y*19349663u + b.z*83492791u);
  return f32(h >> 8u)/8388608.0-1;
}

fn plane(p: vec3i, t: vec3f) -> f32 {
  let a = mix(corner(p),corner(p+vec3i(1,0,0)),t.x);
  let b = mix(corner(p+vec3i(0,1,0)),corner(p+vec3i(1,1,0)),t.x);
  return mix(a,b,t.y);
}

fn noise(p: vec3f) -> f32 {
  let cell = vec3i(floor(p));
  let d = fract(p);
  let t = d*d*(3-2*d);
  return mix(plane(cell,t),plane(cell+vec3i(0,0,1),t),t.z);
}

// xyz = absorption, w = index of refraction.
const air = vec4f(0,0,0,1);
struct Finish { color: vec3f, f0: vec3f, width: f32 }
struct Interface { outside: vec4f, inside: vec4f }
fn dielectric(d: vec3f, n: vec3f, a: f32, b: f32) -> vec4f {
  if (a==b) { return vec4f(d,0); }
  let ci = saturate(-dot(d,n));
  let eta = a/b;
  let k = 1-eta*eta*(1-ci*ci);
  if (k<=0) { return vec4f(0,0,0,1); }
  let ct = sqrt(k);
  let rs = (a*ci-b*ct)/(a*ci+b*ct);
  let rp = (a*ct-b*ci)/(a*ct+b*ci);
  return vec4f(unit(d*eta+n*(eta*ci-ct)),saturate(.5*(rs*rs+rp*rp)));
}

// With one split we only need one saved transmission. Trace its reflection
// first, then resume the main path. Secondary rays cannot split again.
struct Path {
  o: vec3f, d: vec3f, weight: vec3f, medium: vec4f, remaining: u32, canSplit: bool,
}
fn transport(start: Path, first: Hit) -> vec3f {
  var path = start;
  var saved: Path;
  var sum = vec3f(0);
  var h = first;
  loop {
    if (path.remaining==0u) {
      if (saved.remaining==0u) { break; }
      path = saved;
      saved.remaining=0u;
      h = trace(path.o,path.d,1e15,false);
    }
    if (h.id==miss) {
      sum += path.weight*environment(path.o,path.d,0);
      path.remaining=0u;
      continue;
    }
    path.remaining--;
    let tri = triangles[h.id];
    let id = u32(tri.na.w+.5);
    let d = path.d;
    let p = tri.a.xyz*(1-h.u-h.v)+tri.b.xyz*h.u+tri.c.xyz*h.v;
    var g = unit(cross(tri.b.xyz-tri.a.xyz,tri.c.xyz-tri.a.xyz));
    let front = dot(d,g)<0;
    if (!front) { g = -g; }
    var n = unit(tri.na.xyz*(1-h.u-h.v)+tri.nb.xyz*h.u+tri.nc.xyz*h.v);
    if (dot(g,n)<=0) { n = -n; }
    if (dot(d,n)>=0 || dot(reflect(d,n),g)<=0) { n = g; }
    let mirror = unit(reflect(d,n));
    let bounce = p+g*.00021;
    if (opaque(id,p)) {
      let m = coating(id,p,front,d,n);
      var w = path.weight*exp(-path.medium.xyz*h.t);
      let edge = pow(1-saturate(-dot(d,n)),5.0);
      let layer = topcoat(id)*(.04+.96*edge);
      if (layer>0) {
        sum += w*layer*environment(bounce,mirror,.08);
        w *= 1-layer;
      }
      let f = mix(m.f0,vec3f(1),edge);
      let sky = environment(bounce,mirror,m.width);
      sum += w*(1-f)*m.color*direct(p,n);
      if (path.canSplit && path.remaining>0u && m.width<.5) {
        h = trace(bounce,mirror,1e15,false);
        if (h.id!=miss) {
          let factor = ease(.02,.5,m.width);
          sum += w*f*sky*factor;
          path = Path(bounce,mirror,w*f*(1-factor),path.medium,path.remaining,false);
          continue;
        }
      }
      sum += w*f*sky;
      path.remaining=0u;
      continue;
    }

    let boundary = media(id,p);
    var a = boundary.outside;
    var b = boundary.inside;
    if (!front) { let swap = a; a=b; b=swap; }
    path.weight *= exp(-a.xyz*h.t);
    var split = dielectric(d,n,a.w,b.w);
    if (dot(split.xyz,g)>0) { split=dielectric(d,g,a.w,b.w); }
    if (split.w==1) {
      path.o=bounce;
      path.d=mirror;
      path.medium=a;
    } else {
      let w = path.weight;
      path.o=p-g*.00021;
      path.d=split.xyz;
      path.medium=b;
      path.weight=w*(1-split.w);
      if (path.canSplit && split.w>.0005 && path.remaining>0u) {
        saved=path;
        path=Path(bounce,mirror,w*split.w,a,path.remaining,false);
      }
    }
    if (path.remaining>0u) { h=trace(path.o,path.d,1e15,false); }
  }
  return sum;
}
