"""Self-contained HTML viewer (three.js from a CDN) for scrubbing the hull /
point cloud through time. Reads only the serialized outputs."""
import base64
import json

import numpy as np

EDGES = [(11, 12), (23, 24), (11, 23), (12, 24), (11, 13), (13, 15), (12, 14), (14, 16),
         (23, 25), (25, 27), (24, 26), (26, 28), (27, 31), (28, 32), (27, 29), (28, 30),#(15, 19), (16, 20),
         (0, 7), (0, 8)]


HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (1, 5), (5, 6), (6, 7), (7, 8), (5, 9),
              (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
              (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
PARTS = ("pose", "left_hand", "right_hand", "face")


def load_skeleton(path):
    """the exported landmarks JSON -> (metadata, one (N,3) array per frame with NaN
    for missing parts, edge list, per frame names of the missing parts)"""
    data = json.loads(path.read_text())
    meta = data["metadata"]
    sizes = [33, 21, 21, len(meta["vertices"]["face"])]
    start = np.cumsum([0] + sizes)
    edges = [list(e) for e in EDGES]
    for k in (1, 2):
        edges += [[int(start[k]) + a, int(start[k]) + b] for a, b in HAND_EDGES]
    for loop in meta["contours"].get("face", {}).values():
        edges += [[int(start[3]) + a, int(start[3]) + b] for a, b in zip(loop, loop[1:])]
    points, missing = [], []
    for f in data["frames"]:
        P = np.full((int(start[-1]), 3), np.nan)
        gone = []
        for k, part in enumerate(PARTS):
            lm = f[f"{part}_world_landmarks"]
            if lm:
                P[start[k]:start[k + 1]] = [[p["x"], p["y"], p["z"]] for p in lm]
            else:
                gone.append(part.replace("_", " "))
        points.append(P)
        missing.append(gone)
    return meta, points, edges, missing


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def mm(a):
    """metres -> little endian int16 millimetres (NaN -> sentinel)"""
    a = np.asarray(a, float)
    return b64(np.where(np.isfinite(a), np.clip(a * 1000, -32000, 32000), -32768).astype("<i2"))


def build(out, scene, max_points=100_000, budget=2_400_000):
    n = len(scene["frames"])
    per = int(min(max_points, budget // max(n, 1)))
    meta, points, edges, missing = load_skeleton(out / scene["skeleton_file"])
    frames, last = [], None
    for f, J, gone in zip(scene["frames"], points, missing):
        rec = json.loads((out / f).read_text())
        est = rec["estimates"]
        if "hull" in est:
            z = np.load((out / f).with_suffix(".npz"))
            sel = np.random.default_rng(0).permutation(len(z["points"]))[:per]
            last = {"p": mm(z["points"][sel]), "c": b64(z["colors"][sel]),
                    "l": b64(z["part"][sel].astype(np.uint8)) if "part" in z.files else "",
                    "hullT": rec["timestamp_ms"]}
        frames.append({"t": rec["timestamp_ms"], "j": mm(J), "flags": list(est["flags"].keys()),
                       "missing": gone,
                       **(last or {"p": "", "c": "", "l": "", "hullT": None})})
    has_parts = any(f.get("l") for f in frames)
    data = {"hasParts": has_parts, "frames": frames, "edges": edges, "parts": scene["part_names"],
            "floor": scene["floor_y_m"],
            "height": meta["person_height_m"],
            "cameras": [{k: c[k] for k in ("name", "position_m", "R_world_to_cam", "fov_y_deg",
                                           "mesh")} for c in meta["cameras"]]}
    html = TEMPLATE.replace("__DATA__", json.dumps(data).replace("</", "<\\/"))
    (out / "viz" / "viewer.html").write_text(html)


TEMPLATE = r"""<!doctype html><html><head><meta charset="utf-8"><title>4D hull viewer</title>
<style>
html,body{margin:0;height:100%;overflow:hidden;background:#15171a;color:#eee;font:13px system-ui,sans-serif}
#bar{position:fixed;left:0;right:0;bottom:0;padding:10px 14px;background:#0009;display:flex;flex-wrap:wrap;gap:10px;align-items:center}
#time{flex:1;min-width:220px} button,select{background:#2b2f36;color:#eee;border:1px solid #555;border-radius:4px;padding:4px 10px}
#info{position:fixed;left:12px;top:10px;background:#0008;padding:6px 10px;border-radius:4px;white-space:pre}
</style></head><body>
<div id="info">loading...</div>
<div id="bar">
<button id="play">play</button><button id="prev">&#9664;</button><button id="next">&#9654;</button>
<input id="time" type="range" min="0" value="0">
<select id="color"><option value="rgb">video colour</option><option value="part">body part</option></select>
<select id="view"><option value="">free view</option></select>
<label>size <input id="size" type="range" min="2" max="30" value="9"></label>
<label><input id="hull" type="checkbox" checked> hull</label>
<label><input id="skel" type="checkbox" checked> skeleton</label>
<label><input id="cams" type="checkbox" checked> cameras</label>
</div>
<script type="importmap">{"imports":{"three":"https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js",
"three/addons/":"https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/"}}</script>
<script type="module">
import * as THREE from "three";
import {OrbitControls} from "three/addons/controls/OrbitControls.js";
const D = __DATA__;
const bytes = s => Uint8Array.from(atob(s), c => c.charCodeAt(0));
const metres = s => { const i = new Int16Array(bytes(s).buffer);
  return Float32Array.from(i, v => v === -32768 ? NaN : v / 1000); };
const $ = id => document.getElementById(id);
const renderer = new THREE.WebGLRenderer({antialias:true});
renderer.setPixelRatio(devicePixelRatio); renderer.setSize(innerWidth, innerHeight);
document.body.appendChild(renderer.domElement);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(45, innerWidth/innerHeight, 0.02, 50);
camera.position.set(1.6, 0.6, 2.6);
const orbit = new OrbitControls(camera, renderer.domElement);
addEventListener("resize", () => { camera.aspect = innerWidth/innerHeight; camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight); });

const disc = (() => { const c = document.createElement("canvas"); c.width = c.height = 64;
  const g = c.getContext("2d"); g.fillStyle = "#fff"; g.beginPath(); g.arc(32,32,31,0,7); g.fill();
  return new THREE.CanvasTexture(c); })();
function cloud(size){ const g = new THREE.BufferGeometry();
  // round points so that dense clouds look like a surface
  return new THREE.Points(g, new THREE.PointsMaterial({size, vertexColors:true,
    map:disc, alphaTest:0.5})); }
function fill(obj, pos, rgb){
  obj.geometry.dispose(); obj.geometry = new THREE.BufferGeometry();
  obj.geometry.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  const c = new THREE.Color(), col = new Float32Array(rgb.length);
  for (let i = 0; i < rgb.length; i += 3) {
    c.setRGB(rgb[i]/255, rgb[i+1]/255, rgb[i+2]/255, THREE.SRGBColorSpace); c.toArray(col, i); }
  obj.geometry.setAttribute("color", new THREE.BufferAttribute(col, 3));
}
const hull = cloud(0.008); scene.add(hull);
if (!D.hasParts) $("color").style.display = "none";
const skel = new THREE.LineSegments(new THREE.BufferGeometry(),
  new THREE.LineBasicMaterial({color:0xffffff, depthTest:false}));
scene.add(skel);
const grid = new THREE.GridHelper(4, 16, 0x555555, 0x333333); grid.position.y = D.floor; scene.add(grid);
const rig = new THREE.Group(); scene.add(rig);
const palette = D.parts.map((_, i) => new THREE.Color().setHSL((i*0.381)%1, 0.7, 0.55).getHex());

for (const [k, c] of D.cameras.entries()) {
  const P = new THREE.Vector3(...c.position_m);
  const V = c.mesh.vertices.map(v => new THREE.Vector3(...v));
  const pts = c.mesh.edges.flatMap(([a,b]) => [V[a], V[b]]);
  rig.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(pts),
    new THREE.LineBasicMaterial({color:0x66ccff})));
  const cv = document.createElement("canvas"); cv.width = 256; cv.height = 64;
  const g = cv.getContext("2d"); g.fillStyle = "#9df"; g.font = "32px sans-serif"; g.textAlign = "center";
  g.fillText(c.name, 128, 42);
  const label = new THREE.Sprite(new THREE.SpriteMaterial({map:new THREE.CanvasTexture(cv), depthTest:false}));
  label.scale.set(0.4, 0.1, 1); label.position.copy(P).y += 0.14; rig.add(label);
  $("view").add(new Option("view from " + c.name, k));
}

const cache = new Map();
function decode(i){
  if (!cache.has(i)) { const f = D.frames[i];
    cache.set(i, {p:metres(f.p), c:bytes(f.c), l:bytes(f.l), j:metres(f.j)}); }
  return cache.get(i);
}
let cur = 0;
function show(i){
  cur = (i + D.frames.length) % D.frames.length;
  const f = D.frames[cur], d = decode(cur);
  let rgb = d.c;
  if ($("color").value === "part") { rgb = new Uint8Array(d.l.length*3);
    d.l.forEach((v,k) => { const h = palette[v]; rgb.set([h>>16, (h>>8)&255, h&255], 3*k); }); }
  fill(hull, d.p, rgb);
  const L = [];
  for (const [a,b] of D.edges) if (isFinite(d.j[3*a]) && isFinite(d.j[3*b]))
    L.push(...d.j.slice(3*a, 3*a+3), ...d.j.slice(3*b, 3*b+3));
  skel.geometry.dispose(); skel.geometry = new THREE.BufferGeometry();
  skel.geometry.setAttribute("position", new THREE.Float32BufferAttribute(L, 3));
  $("time").value = cur;
  $("info").textContent = `frame ${cur+1}/${D.frames.length}   t = ${Math.round(f.t)} ms` +
    `\nperson height ${D.height.toFixed(3)} m` +
    "\nnot available: " + (f.missing.length ? f.missing.join(", ") : "") +
    "\n" + (f.hullT !== null && f.hullT !== f.t ? `hull from t = ${Math.round(f.hullT)} ms` : "") +
    (f.flags.length ? "\n" + f.flags.join("\n") : "");
}
$("time").max = D.frames.length - 1;
$("time").oninput = e => show(+e.target.value);
$("color").onchange = () => show(cur);
$("prev").onclick = () => show(cur-1); $("next").onclick = () => show(cur+1);
let timer = null;
$("play").onclick = () => {
  if (timer) { clearInterval(timer); timer = null; $("play").textContent = "play"; return; }
  const gaps = D.frames.slice(1).map((f,i) => f.t - D.frames[i].t).sort((a,b) => a-b);
  const dt = gaps.length ? gaps[gaps.length >> 1] : 200;
  timer = setInterval(() => show(cur+1), Math.max(dt, 30)); $("play").textContent = "pause";
};
addEventListener("keydown", e => { if (e.key === "ArrowRight") show(cur+1);
  if (e.key === "ArrowLeft") show(cur-1); if (e.key === " ") { e.preventDefault(); $("play").click(); } });
// three.js point size ignores the field of view: divide by tan(fov/2) to get metres
const resize = () => { hull.material.size = $("size").value/1000 /
  Math.tan(camera.fov*Math.PI/360); };
$("size").oninput = resize; resize();
for (const [id, o] of [["hull",hull],["skel",skel],["cams",rig]])
  $(id).onchange = e => { o.visible = e.target.checked; };
$("view").onchange = e => {
  if (e.target.value === "") { camera.fov = 45; camera.position.set(1.6,0.6,2.6); camera.up.set(0,1,0);
    orbit.target.set(0,0,0); $("cams").checked = rig.visible = true; }
  else { const c = D.cameras[+e.target.value], R = c.R_world_to_cam, P = new THREE.Vector3(...c.position_m);
    const fwd = new THREE.Vector3(...R[2]), dist = -P.dot(fwd);
    camera.fov = c.fov_y_deg; camera.position.copy(P); camera.up.set(-R[1][0], -R[1][1], -R[1][2]);
    orbit.target.copy(P).addScaledVector(fwd, dist); $("cams").checked = rig.visible = false; }
  resize(); camera.updateProjectionMatrix(); camera.lookAt(orbit.target); orbit.update();
};
show(0);
renderer.setAnimationLoop(() => { if (!$("view").value) orbit.update(); renderer.render(scene, camera); });
</script></body></html>
"""
