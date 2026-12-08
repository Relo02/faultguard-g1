// Robot viewer of the workbench: the G1 (URDF with Dex3 hands) replaying the analysed run, the
// orchestrator's corrected run and, once revealed, the original recording, in one scene that
// can be orbited. The analysed robot carries the fault likelihood of the findings as a heat
// map on its links, the depth cloud of its head camera, and below the scene the camera video.
// Everything shown comes from /api/viewer; text is inserted as text, never as markup.

const $ = (id) => document.getElementById(id);
const el = (tag, props = {}, ...children) => {
  const node = Object.assign(document.createElement(tag), props);
  for (const child of children) node.append(child);
  return node;
};
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));

const ROBOTS = [
  {key: "analysed", label: "Analysed run", tint: 0xc9cfd8, slot: 0},
  {key: "corrected", label: "Corrected run", tint: 0x7fb0f5, slot: -1},
  {key: "original", label: "Original recording", tint: 0x79cf98, slot: 1},
];
const SPACING = 0.85;      // metres between robots standing side by side
const MAX_RANGE_MM = 3500; // depth beyond this is not drawn

const V = {
  three: null, model: null, geometries: new Map(), scene: null, camera: null, renderer: null, controls: null,
  robots: {}, data: null, time: 0, playing: false, speed: 1, last: 0, loaded: false, loading: null,
  cloud: null, depth: null, depthFrame: -1, pixels: null, overlay: false, focus: null,
  physics: null, physicsFor: null, follow: {x: 0, y: 0},
};

// ---- URDF ------------------------------------------------------------------------------------
function numbers(text, fallback) {
  return text ? text.trim().split(/\s+/).map(Number) : fallback;
}

function parseURDF(text) {
  const xml = new DOMParser().parseFromString(text, "application/xml");
  const links = {}, joints = [], children = new Set();
  for (const link of xml.querySelectorAll("robot > link")) {
    const visuals = [];
    for (const visual of link.querySelectorAll(":scope > visual")) {
      const mesh = visual.querySelector("geometry > mesh");
      if (!mesh) continue;
      const origin = visual.querySelector(":scope > origin");
      visuals.push({file: mesh.getAttribute("filename"), xyz: numbers(origin?.getAttribute("xyz"), [0, 0, 0]),
                    rpy: numbers(origin?.getAttribute("rpy"), [0, 0, 0])});
    }
    links[link.getAttribute("name")] = {visuals};
  }
  for (const joint of xml.querySelectorAll("robot > joint")) {
    const origin = joint.querySelector(":scope > origin");
    const child = joint.querySelector("child").getAttribute("link");
    children.add(child);
    joints.push({name: joint.getAttribute("name"), type: joint.getAttribute("type"),
                 parent: joint.querySelector("parent").getAttribute("link"), child,
                 xyz: numbers(origin?.getAttribute("xyz"), [0, 0, 0]), rpy: numbers(origin?.getAttribute("rpy"), [0, 0, 0]),
                 axis: numbers(joint.querySelector("axis")?.getAttribute("xyz"), [0, 0, 1])});
  }
  // the root is the link that is nobody's child and has parts hanging from it
  const parents = new Set(joints.map((j) => j.parent));
  const root = Object.keys(links).find((name) => !children.has(name) && parents.has(name)) || Object.keys(links)[0];
  return {links, joints, root};
}

async function loadModel(url, onProgress) {
  const T = V.three;
  const base = url.slice(0, url.lastIndexOf("/") + 1);
  const model = parseURDF(await (await fetch(url)).text());
  const files = [...new Set(Object.values(model.links).flatMap((l) => l.visuals.map((v) => v.file)))];
  const loader = new T.STLLoader();
  let done = 0;
  await Promise.all(files.map(async (file) => {
    const geometry = loader.parse(await (await fetch(base + file)).arrayBuffer());
    geometry.computeVertexNormals();
    V.geometries.set(file, geometry);
    onProgress(++done / files.length);
  }));
  return model;
}

function buildRobot(spec) {
  const T = V.three, model = V.model;
  const root = new T.Group(), links = {}, joints = {};
  const make = (name) => {
    const group = new T.Group();
    const meshes = [];
    for (const visual of model.links[name]?.visuals || []) {
      const material = new T.MeshStandardMaterial({color: spec.tint, roughness: 0.62, metalness: 0.12});
      const mesh = new T.Mesh(V.geometries.get(visual.file), material);
      mesh.position.set(...visual.xyz);
      mesh.rotation.set(visual.rpy[0], visual.rpy[1], visual.rpy[2], "ZYX");
      group.add(mesh);
      meshes.push(mesh);
    }
    links[name] = {group, meshes, heat: 0};
    return group;
  };
  const attach = (parentName, parentGroup) => {
    for (const joint of model.joints.filter((j) => j.parent === parentName)) {
      const origin = new T.Group();
      origin.position.set(...joint.xyz);
      origin.rotation.set(joint.rpy[0], joint.rpy[1], joint.rpy[2], "ZYX");
      const pivot = new T.Group();
      origin.add(pivot);
      parentGroup.add(origin);
      const child = make(joint.child);
      pivot.add(child);
      joints[joint.name] = {pivot, axis: new T.Vector3(...joint.axis).normalize(), child: joint.child, type: joint.type};
      attach(joint.child, child);
    }
  };
  const base = make(model.root);
  root.add(base);
  attach(model.root, base);
  const disc = new T.Mesh(new T.CircleGeometry(0.36, 48),
    new T.MeshBasicMaterial({color: spec.tint, transparent: true, opacity: 0.22, depthWrite: false}));
  disc.position.z = 0.002;
  const holder = new T.Group();   // stands on the ground; `root` is lifted so that the feet touch it
  holder.add(root, disc);
  return {spec, holder, root, disc, links, joints, base: new T.Color(spec.tint), label: null, grounded: false};
}

function setPose(robot, track, fallback, frame) {
  const i = Math.floor(frame), a = frame - i;
  for (const name in robot.joints) {
    const series = (track && track[name]) || (fallback && fallback[name]);
    if (!series) continue;
    const j = Math.min(i + 1, series.length - 1);
    const q = series[Math.min(i, series.length - 1)] * (1 - a) + series[j] * a;
    robot.joints[name].pivot.quaternion.setFromAxisAngle(robot.joints[name].axis, q);
  }
}

function setBase(robot, run, frame) {
  // pelvis pose computed by the physics simulation (position in metres, quaternion w x y z)
  const T = V.three, n = run.pos.length;
  const i = Math.min(Math.floor(frame), n - 1), j = Math.min(i + 1, n - 1), a = frame - Math.floor(frame);
  const p = run.pos[i], p2 = run.pos[j], q = run.quat[i], q2 = run.quat[j];
  robot.root.position.set(p[0] * (1 - a) + p2[0] * a, p[1] * (1 - a) + p2[1] * a, p[2] * (1 - a) + p2[2] * a);
  robot.root.quaternion.set(q[1], q[2], q[3], q[0]).slerp(new T.Quaternion(q2[1], q2[2], q2[3], q2[0]), a);
  robot.grounded = false;  // the recorded replay puts the robot back on the floor itself
}

function physicsOn() {
  return Boolean(V.physics && V.physics.state === "ready" && $("viewer-physics").checked);
}

async function loadPhysics() {
  // the runs simulated with physics; asked again whenever a run is added (corrected, original)
  const data = V.data, id = V.analysisId;
  const key = `${id}|${data.corrections.length}|${data.original !== null}|${data.findings.length}`;
  if (V.physicsFor === key) return;
  V.physicsFor = key;
  const note = $("viewer-physics-note");
  note.classList.add("busy");
  note.textContent = "simulating the physics…";
  let result = null;
  try {
    const response = await fetch("/api/viewer/physics");
    result = response.ok ? await response.json() : {state: "unavailable", hint: "The physics simulation failed."};
  } catch (error) { result = {state: "unavailable", hint: "The physics simulation could not be reached."}; }
  if (V.physicsFor !== key) return;  // another analysis was opened meanwhile
  V.physics = result;
  note.classList.remove("busy");
  $("viewer-physics").disabled = result.state !== "ready";
  const base = {recorded: "pelvis on the recorded odometry", fixed: "pelvis held in place", free: "free base"}[result.base] || "";
  note.textContent = result.state === "ready"
    ? `${result.engine}, ${Math.round(1 / result.timestep_s)} Hz, ${base}` : result.hint;
  for (const robot of Object.values(V.robots)) { robot.grounded = false; robot.snap = true; }
  physicsPanel();
}

function physicsPanel() {
  const box = $("viewer-physics-box"), p = V.physics;
  box.replaceChildren();
  if (!p) return;
  if (p.state !== "ready") { box.append(el("p", {className: "muted", textContent: p.hint})); return; }
  const names = {analysed: "Analysed run", corrected: "Corrected run", original: "Original recording"};
  for (const key of ["analysed", "corrected", "original"]) {
    const run = p.runs[key];
    if (!run) continue;
    const m = run.metrics, list = el("ul");
    const worst = m.worst_tracking[0];
    list.append(el("li", {textContent: `joints reach their targets within ${m.tracking_rms_rad} rad RMS` +
      (worst ? ` (furthest: ${worst.joint.replace("_joint", "").replaceAll("_", " ")}, up to ${worst.max_rad} rad)` : "")}));
    if (m.torque_saturated.length) {
      list.append(el("li", {className: "warn", textContent: "motor torque limit reached: " + m.torque_saturated.slice(0, 3).map((s) =>
        `${s.joint.replace("_joint", "").replaceAll("_", " ")} ${Math.round(100 * s.share)}% of the time`).join(", ")}));
    } else list.append(el("li", {textContent: "no motor reaches its torque limit"}));
    list.append(el("li", {textContent: `robot touching itself ${Math.round(100 * m.self_contact_share)}% of the time` +
      (m.base === "fixed" ? "" : `; a foot on the floor ${Math.round(100 * m.foot_contact_share)}%`)}));
    if (m.fell) list.append(el("li", {className: "warn", textContent: "the robot fell"}));
    box.append(el("div", {className: `physics-run ${key}`}, el("b", {textContent: names[key]}), list));
  }
  for (const h of p.hands) {
    box.append(el("p", {className: "muted", textContent:
      `Hands, ${names[h.a].toLowerCase()} against ${names[h.b].toLowerCase()}: right ${(100 * h.right.rms_m).toFixed(1)} cm apart on average (max ${(100 * h.right.max_m).toFixed(1)}), left ${(100 * h.left.rms_m).toFixed(1)} cm (max ${(100 * h.left.max_m).toFixed(1)}).`}));
  }
  const why = {recorded: "The pelvis follows the odometry recorded by the robot: the recordings do not contain the balance controller that kept it upright, so balance itself is not re-simulated. Collision shapes are convex approximations of the links.",
               fixed: "This recording has no base pose: the pelvis is held in place and the feet do not carry the robot.",
               free: "Free base: without the robot's balance controller, which is not in the recordings, the robot falls."}[p.base];
  if (why) box.append(el("p", {className: "muted", textContent: why}));
}

function ground(robot) {
  // put the lowest point of the robot on the floor, once, in its first pose
  const T = V.three;
  robot.root.position.set(0, 0, 0);
  robot.root.quaternion.identity();
  robot.holder.updateMatrixWorld(true);
  const box = new T.Box3().setFromObject(robot.root);
  robot.root.position.z = -box.min.z;
  robot.grounded = true;
}

// ---- scene -----------------------------------------------------------------------------------
async function ensureThree() {
  if (V.three) return;
  const [core, orbit, stl] = await Promise.all([import("three"), import("/assets/vendor/OrbitControls.js"),
                                                import("/assets/vendor/STLLoader.js")]);
  V.three = {...core, OrbitControls: orbit.OrbitControls, STLLoader: stl.STLLoader};
  const T = V.three;
  T.Object3D.DEFAULT_UP.set(0, 0, 1);  // URDF is z-up
  const stage = $("viewer-stage");
  V.scene = new T.Scene();
  V.camera = new T.PerspectiveCamera(42, 1.6, 0.05, 40);
  V.camera.position.set(2.7, -1.5, 1.55);
  V.renderer = new T.WebGLRenderer({antialias: true, alpha: true});
  V.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  stage.prepend(V.renderer.domElement);
  V.controls = new T.OrbitControls(V.camera, V.renderer.domElement);
  V.controls.target.set(0, 0, 0.8);
  V.controls.enableDamping = true;
  V.controls.dampingFactor = 0.08;
  V.controls.maxDistance = 9;
  V.controls.minDistance = 0.5;
  V.scene.add(new T.HemisphereLight(0xffffff, 0x4a5568, 1.05));
  const key = new T.DirectionalLight(0xffffff, 1.5);
  key.position.set(3, -2, 5);
  V.scene.add(key);
  const fill = new T.DirectionalLight(0xbfd4ff, 0.5);
  fill.position.set(-3, 3, 2);
  V.scene.add(fill);
  const grid = new T.GridHelper(8, 32, 0x6b7a90, 0x3a4658);
  grid.rotation.x = Math.PI / 2;
  grid.material.transparent = true;
  grid.material.opacity = 0.35;
  V.scene.add(grid);
  new ResizeObserver(resize).observe(stage);
  resize();
  requestAnimationFrame(tick);
}

function resize() {
  const stage = $("viewer-stage");
  const w = stage.clientWidth, h = stage.clientHeight;
  if (!w || !h || !V.renderer) return;
  V.renderer.setSize(w, h, false);
  V.camera.aspect = w / h;
  V.camera.updateProjectionMatrix();
}

function layout() {
  const T = V.three;
  const present = ROBOTS.filter((r) => V.robots[r.key]?.holder.visible);
  for (const spec of ROBOTS) {
    const robot = V.robots[spec.key];
    if (!robot) continue;
    const y = V.overlay ? 0 : spec.slot * SPACING * (present.length > 1 ? 1 : 0);
    robot.target = new T.Vector3(0, y, 0);
    const ghost = V.overlay && spec.key !== "analysed";
    for (const link of Object.values(robot.links)) {
      for (const mesh of link.meshes) {
        mesh.material.transparent = ghost;
        mesh.material.opacity = ghost ? 0.38 : 1;
        mesh.material.depthWrite = !ghost;
      }
    }
  }
}

// ---- heat map --------------------------------------------------------------------------------
function likelihood(finding, t) {
  // the fused likelihood of the checks at this moment of the replay
  const k = Math.round((t - finding.t0 - finding.window_s / 2) / finding.hop_s);
  const v = finding.fused[clamp(k, 0, finding.fused.length - 1)];
  return v == null ? 0 : v;
}

function heatOf(finding, t) {
  // what the link shows: the live likelihood, and once the checks have suspected or confirmed
  // the fault the link stays marked (amber, then red) so its location remains visible
  let held = 0;
  if (finding.first_suspected_s != null && t >= finding.first_suspected_s) held = 0.4;
  if (finding.confirmed_s != null && t >= finding.confirmed_s) held = 0.5 + 0.5 * (finding.confidence || 0);
  return Math.max(likelihood(finding, t), held);
}

function heatColour(T, base, v) {
  // base -> amber -> red, as the likelihood of a fault on this link goes from 0 to 1
  const out = base.clone();
  if (v <= 0.02) return out;
  const amber = new T.Color(0xf2a444), red = new T.Color(0xef4a3c);
  return v < 0.5 ? out.lerp(amber, v / 0.5) : amber.lerp(red, (v - 0.5) / 0.5);
}

function paintHeat(t) {
  const T = V.three, robot = V.robots.analysed;
  if (!robot) return;
  for (const link of Object.values(robot.links)) link.heat = 0;
  for (const f of V.data.findings) {
    const v = heatOf(f, t);
    const names = [...f.joints.map((j) => robot.joints[j]?.child), ...f.links].filter(Boolean);
    for (const name of names) if (robot.links[name]) robot.links[name].heat = Math.max(robot.links[name].heat, v);
  }
  const pulse = 0.75 + 0.25 * Math.sin(performance.now() / 180);
  for (const link of Object.values(robot.links)) {
    const colour = heatColour(T, robot.base, link.heat);
    for (const mesh of link.meshes) {
      mesh.material.color.copy(colour);
      mesh.material.emissive.copy(colour).multiplyScalar(link.heat > 0.02 ? 0.55 * link.heat * pulse : 0);
    }
  }
}

// ---- depth cloud -----------------------------------------------------------------------------
async function loadDepth(meta) {
  const T = V.three;
  V.depth = null;
  V.depthFrame = -1;
  if (V.cloud) { V.cloud.parent?.remove(V.cloud); V.cloud.geometry.dispose(); V.cloud = null; }
  if (!meta) return;
  const buffer = await (await fetch(meta.url)).arrayBuffer();
  const [w, h] = meta.size;
  V.depth = {meta, mm: new Uint16Array(buffer), w, h, n: w * h};
  const geometry = new T.BufferGeometry();
  geometry.setAttribute("position", new T.BufferAttribute(new Float32Array(3 * w * h), 3));
  geometry.setAttribute("color", new T.BufferAttribute(new Float32Array(3 * w * h), 3));
  V.cloud = new T.Points(geometry, new T.PointsMaterial({size: 0.014, vertexColors: true, sizeAttenuation: true}));
  V.cloud.frustumCulled = false;
  const mount = V.robots.analysed?.links[meta.mount] || V.robots.analysed?.links.torso_link;
  if (mount) mount.group.add(V.cloud);
  V.pixels = el("canvas", {width: w, height: h}).getContext("2d", {willReadFrequently: true});
}

function paintDepth(t) {
  const d = V.depth;
  if (!d || !V.cloud) return;
  V.cloud.visible = $("viewer-cloud").checked;
  if (!V.cloud.visible) return;
  const ts = d.meta.src_ts;
  let k = 0;
  while (k + 1 < ts.length && Math.abs(ts[k + 1] - t) <= Math.abs(ts[k] - t)) k += 1;
  const video = $("viewer-video");
  const coloured = video.readyState >= 2 && video.videoWidth > 0;
  if (k === V.depthFrame && !coloured) return;
  V.depthFrame = k;
  let rgb = null;
  if (coloured) {
    try { V.pixels.drawImage(video, 0, 0, d.w, d.h); rgb = V.pixels.getImageData(0, 0, d.w, d.h).data; } catch (error) { rgb = null; }
  }
  const {fx, fy, cx, cy} = d.meta.intrinsics;
  const zoom = (d.meta.colour_focal || fx) / fx;  // the colour image sees a narrower field than the depth image
  const position = V.cloud.geometry.attributes.position.array, colour = V.cloud.geometry.attributes.color.array;
  let n = 0;
  for (let v = 0; v < d.h; v++) {
    for (let u = 0; u < d.w; u++) {
      const i = v * d.w + u, mm = d.mm[k * d.n + i];
      if (!mm || mm > MAX_RANGE_MM) continue;
      const z = mm / 1000, x = (u - cx) / fx * z, y = (v - cy) / fy * z;
      // camera optical frame (x right, y down, z forward) -> link frame (x forward, y left, z up)
      position[3 * n] = z; position[3 * n + 1] = -x; position[3 * n + 2] = -y;
      const uc = Math.round(cx + (u - cx) * zoom), vc = Math.round(cy + (v - cy) * zoom);
      if (rgb && uc >= 0 && uc < d.w && vc >= 0 && vc < d.h) {
        const c = 4 * (vc * d.w + uc);
        colour[3 * n] = rgb[c] / 255; colour[3 * n + 1] = rgb[c + 1] / 255; colour[3 * n + 2] = rgb[c + 2] / 255;
      } else {
        const s = clamp(1 - z / 2.5, 0, 1);
        colour[3 * n] = 0.25 + 0.5 * s; colour[3 * n + 1] = 0.45 + 0.4 * s; colour[3 * n + 2] = 0.95 - 0.3 * s;
      }
      n += 1;
    }
  }
  V.cloud.geometry.setDrawRange(0, n);
  V.cloud.geometry.attributes.position.needsUpdate = true;
  V.cloud.geometry.attributes.color.needsUpdate = true;
}

// ---- playback --------------------------------------------------------------------------------
function duration() {
  return V.data ? (V.data.frames - 1) / V.data.rate : 0;
}

function setTime(t, fromUser = false) {
  V.time = clamp(t, 0, duration());
  const video = $("viewer-video");
  if (video.src && (fromUser || Math.abs(video.currentTime - V.time) > 0.3)) {
    try { video.currentTime = V.time; } catch (error) { /* not seekable yet */ }
  }
}

function setPlaying(on) {
  V.playing = on;
  V.last = performance.now();
  $("viewer-play").textContent = on ? "Pause" : "Play";
  $("viewer-play").setAttribute("aria-pressed", String(on));
  const video = $("viewer-video");
  if (!video.src) return;
  video.playbackRate = V.speed;
  if (on) video.play().catch(() => {}); else video.pause();
}

function tick(now) {
  requestAnimationFrame(tick);
  if (!V.data || !V.loaded || $("viewer-stage").offsetParent === null) { V.last = now; return; }
  if (V.playing) {
    const next = V.time + (now - V.last) / 1000 * V.speed;
    if (next >= duration()) { setTime(0, true); } else { setTime(next); }
  }
  V.last = now;
  const frame = V.time * V.data.rate, t = V.data.t0 + V.time;
  const tracks = {analysed: V.data.analysed, corrected: V.data.corrected, original: V.data.original};
  const simulated = physicsOn();
  for (const spec of ROBOTS) {
    const robot = V.robots[spec.key];
    if (!robot || !robot.holder.visible) continue;
    const run = simulated ? (V.physics.runs[spec.key] || V.physics.runs.analysed) : null;
    if (run) { setPose(robot, run.q, null, frame); setBase(robot, run, frame); }
    else { setPose(robot, tracks[spec.key], V.data.analysed, frame); if (!robot.grounded) ground(robot); }
    robot.disc.position.x = run ? robot.root.position.x : 0; robot.disc.position.y = run ? robot.root.position.y : 0;
    if (robot.snap) { robot.holder.position.copy(robot.target); robot.snap = false; }
    else robot.holder.position.lerp(robot.target, 0.12);
  }
  // the view travels with the robot when it walks: shift it by however far the robot has gone
  // since the last frame (zero when the recorded angles are replayed in place)
  const at = simulated ? V.robots.analysed.root.position : {x: 0, y: 0};
  const dx = at.x - V.follow.x, dy = at.y - V.follow.y;
  if (dx || dy) {
    V.camera.position.x += dx; V.camera.position.y += dy;
    V.controls.target.x += dx; V.controls.target.y += dy;
    if (V.focus) { V.focus.x += dx; V.focus.y += dy; }
    V.follow = {x: at.x, y: at.y};
  }
  paintHeat(t);
  paintDepth(t);
  if (V.focus) { V.controls.target.lerp(V.focus, 0.08); if (V.controls.target.distanceTo(V.focus) < 0.01) V.focus = null; }
  V.controls.update();
  V.renderer.render(V.scene, V.camera);
  labels();
  $("viewer-seek").value = String(Math.round(1000 * V.time / Math.max(duration(), 1e-6)));
  $("viewer-time").textContent = `${V.time.toFixed(1)} / ${duration().toFixed(1)} s`;
  hud(t);
}

function labels() {
  const T = V.three, stage = $("viewer-stage");
  for (const spec of ROBOTS) {
    const robot = V.robots[spec.key];
    if (!robot || !robot.label) continue;
    robot.label.hidden = !robot.holder.visible;
    if (!robot.holder.visible) continue;
    const p = new T.Vector3(robot.holder.position.x, robot.holder.position.y, 1.42).project(V.camera);
    robot.label.style.left = `${(p.x * 0.5 + 0.5) * stage.clientWidth}px`;
    robot.label.style.top = `${(-p.y * 0.5 + 0.5) * stage.clientHeight}px`;
    robot.label.style.opacity = p.z < 1 ? "1" : "0";
  }
}

function hud(t) {
  // which findings are 'hot' at this moment of the replay
  for (const chip of $("viewer-findings").children) {
    const f = V.data.findings[Number(chip.dataset.index)];
    const v = f ? heatOf(f, t) : 0;
    chip.style.setProperty("--heat", v.toFixed(2));
    chip.classList.toggle("hot", v >= 0.5);
    chip.querySelector("i").style.width = `${Math.round(100 * v)}%`;
  }
}

// ---- panel -----------------------------------------------------------------------------------
function markers() {
  const box = $("viewer-marks");
  box.replaceChildren();
  const total = Math.max(duration(), 1e-6);
  const add = (time, cls, title) => {
    if (time == null) return;
    const x = clamp((time - V.data.t0) / total, 0, 1);
    const mark = el("span", {className: `mark ${cls}`, title});
    mark.style.left = `${100 * x}%`;
    box.append(mark);
  };
  for (const f of V.data.findings) {
    add(f.first_suspected_s, "suspected", `${f.label}: first suspected at ${f.first_suspected_s?.toFixed(1)} s`);
    add(f.confirmed_s, "confirmed", `${f.label}: confirmed at ${f.confirmed_s?.toFixed(1)} s`);
  }
  for (const truth of V.data.truth || []) add(truth.t0, "truth", `injected at ${truth.t0.toFixed(1)} s`);
}

function side() {
  const data = V.data;
  const findings = $("viewer-findings");
  findings.replaceChildren();
  data.findings.forEach((f, index) => {
    const chip = el("button", {type: "button", className: `chip ${f.verdict}`, title: "Look at this part of the robot"},
      el("b", {textContent: f.label}), el("span", {textContent: ` ${f.fault_label || "no hypothesis"}`}), el("i"));
    chip.dataset.index = String(index);
    chip.addEventListener("click", () => focusOn(f));
    findings.append(chip);
  });
  if (!data.findings.length) {
    findings.append(el("p", {className: "muted", textContent: window.fgState?.analysis?.diagnosed
      ? "The orchestrator found no fault: nothing is highlighted." : "Fault locations appear here after the diagnosis."}));
  }
  const box = $("viewer-corrections");
  box.replaceChildren();
  for (const c of data.corrections) {
    const card = el("div", {className: "correction"}, el("b", {textContent: c.component_label}),
      el("p", {textContent: c.method + (c.note ? `. ${c.note}` : "")}));
    const facts = [];
    if (c.changed_rms_rad != null) facts.push(`changed by ${c.changed_rms_rad} rad RMS (max ${c.changed_max_rad})`);
    if (c.tracking_error_before_rad != null) facts.push(`distance from the commanded motion ${c.tracking_error_before_rad} -> ${c.tracking_error_after_rad} rad`);
    if (facts.length) card.append(el("p", {className: "muted", textContent: facts.join("; ")}));
    if (c.score) {
      const share = c.score.recovered == null ? 0 : clamp(c.score.recovered, 0, 1);
      const bar = el("div", {className: "recovered"}, el("i"));
      card.append(el("p", {className: "muted", textContent:
        `Against the original recording: ${c.score.distance_before_rad} rad away before, ${c.score.distance_after_rad} rad after` +
        (c.score.recovered == null ? "" : ` (${Math.round(100 * c.score.recovered)}% of the fault's deviation removed)`)}), bar);
      requestAnimationFrame(() => { bar.firstChild.style.width = `${Math.round(100 * share)}%`; });
    }
    box.append(card);
  }
  if (!data.corrections.length && data.findings.length) {
    box.append(el("p", {className: "muted", textContent: "No correction was simulated: only confirmed faults are corrected."}));
  }
  $("viewer-show-corrected").disabled = !data.corrections.length;
  $("viewer-show-original").disabled = data.original === null;
  $("viewer-reveal").hidden = data.original !== null;
  $("viewer-cloud").disabled = !data.depth;
  $("viewer-cloud-note").textContent = data.depth
    ? (data.depth.assumed_intrinsics ? "camera intrinsics assumed" : "")
    : "no depth imported for this recording (fg episodes fetch --depth)";
  $("viewer-video-note").textContent = data.video ? "" : "No camera video for this recording (fg episodes fetch --frames).";
}

function focusOn(finding) {
  const T = V.three, robot = V.robots.analysed;
  const name = robot.joints[finding.joints[0]]?.child || finding.links[0];
  const link = robot.links[name];
  if (!link) return;
  V.focus = link.group.getWorldPosition(new T.Vector3());
  if (finding.first_suspected_s != null) setTime(Math.max(0, finding.first_suspected_s - V.data.t0 - 1.5), true);
  setPlaying(true);
}

function visibility() {
  if (!V.robots.analysed) return;
  for (const key of ["corrected", "original"]) {   // a robot that appears walks out from the analysed one
    if (!V.robots[key].holder.visible) V.robots[key].holder.position.copy(V.robots.analysed.holder.position);
  }
  V.robots.corrected.holder.visible = $("viewer-show-corrected").checked && V.data.corrections.length > 0;
  V.robots.original.holder.visible = $("viewer-show-original").checked && V.data.original !== null;
  V.overlay = $("viewer-overlay").checked;
  layout();
}

async function refresh() {
  const card = $("viewer-card");
  if (!card) return;
  let data;
  try {
    const response = await fetch("/api/viewer");
    if (!response.ok) { card.dataset.ready = "0"; $("viewer-body").hidden = true; $("viewer-wait").hidden = false; return; }
    data = await response.json();
  } catch (error) { return; }
  card.dataset.ready = "1";
  $("viewer-wait").hidden = true;
  const previous = V.data;
  const sameRecording = previous && previous.frames === data.frames && previous.t0 === data.t0
    && window.fgState?.analysis?.id === V.analysisId;
  V.data = data;
  V.analysisId = window.fgState?.analysis?.id;
  const note = $("viewer-note");
  if (!data.assets.ready) {
    $("viewer-body").hidden = true;
    note.hidden = false;
    note.textContent = "The robot model is not downloaded yet. Run  fg assets fetch  once (about 30 MB: the Unitree G1 description and the 3D library), then reload this page.";
    return;
  }
  $("viewer-body").hidden = false;
  note.hidden = true;
  if (!V.loaded) {
    if (!V.loading) {
      V.loading = (async () => {
        const progress = $("viewer-progress");
        progress.hidden = false;
        await ensureThree();
        V.model = await loadModel(data.assets.urdf, (share) => { progress.firstElementChild.style.width = `${Math.round(100 * share)}%`; });
        for (const spec of ROBOTS) {
          const robot = buildRobot(spec);
          robot.label = el("span", {className: `robot-label ${spec.key}`, textContent: spec.label});
          $("viewer-stage").append(robot.label);
          robot.target = new V.three.Vector3();
          V.scene.add(robot.holder);
          V.robots[spec.key] = robot;
        }
        progress.hidden = true;
        V.loaded = true;
      })();
    }
    try { await V.loading; } catch (error) {
      note.hidden = false;
      note.textContent = `The robot model could not be loaded (${error.message}).`;
      V.loading = null;
      return;
    }
  }
  // a new result of the same recording keeps the playback position
  if (!sameRecording) {
    for (const robot of Object.values(V.robots)) { robot.grounded = false; robot.snap = true; }
    const video = $("viewer-video");
    if (data.video) { video.src = `${data.video}?a=${encodeURIComponent(V.analysisId || "")}`; video.load(); }
    else { video.removeAttribute("src"); video.load(); }
    $("viewer-video").hidden = !data.video;
    await loadDepth(data.depth);
    setTime(0, true);
  }
  if (data.corrections.length && !(previous && sameRecording && previous.corrections.length)) $("viewer-show-corrected").checked = true;
  if (data.original !== null && !(previous && sameRecording && previous.original !== null)) $("viewer-show-original").checked = true;
  side();
  markers();
  visibility();
  loadPhysics();
  resize();
  if (!sameRecording || (data.findings.length && !(previous && previous.findings.length))) setPlaying(true);
  // #viewer=12.5 opens the viewer paused at that second of the recording
  const at = /viewer=([\d.]+)/.exec(location.hash);
  if (at && !V.hashUsed) {
    V.hashUsed = true;
    document.dispatchEvent(new CustomEvent("fg:tab", {detail: "robot"}));
    setPlaying(false);
    setTime(Number(at[1]), true);
  }
}

// ---- wiring ----------------------------------------------------------------------------------
if ($("viewer-card")) {
  $("viewer-play").addEventListener("click", () => setPlaying(!V.playing));
  $("viewer-seek").addEventListener("input", (event) => setTime(Number(event.target.value) / 1000 * duration(), true));
  $("viewer-speed").addEventListener("change", (event) => {
    V.speed = Number(event.target.value) || 1;
    $("viewer-video").playbackRate = V.speed;
  });
  for (const id of ["viewer-show-corrected", "viewer-show-original", "viewer-overlay"]) $(id).addEventListener("change", visibility);
  $("viewer-physics").addEventListener("change", () => {
    for (const robot of Object.values(V.robots)) { robot.grounded = false; robot.root.position.set(0, 0, 0); robot.root.quaternion.identity(); }
  });
  $("viewer-reset").addEventListener("click", () => {
    if (!V.camera) return;
    V.camera.position.set(V.follow.x + 2.7, V.follow.y - 1.5, 1.55);  // around where the robot has walked to
    V.focus = new V.three.Vector3(V.follow.x, V.follow.y, 0.8);
  });
  $("viewer-reveal").addEventListener("click", () => document.dispatchEvent(new CustomEvent("fg:reveal")));
  document.addEventListener("fg:analysis", refresh);
  document.addEventListener("keydown", (event) => {
    if (event.code === "Space" && document.activeElement === $("viewer-stage")) { event.preventDefault(); setPlaying(!V.playing); }
  });
  if (window.fgState?.open && window.fgState.workbench) refresh();
}
