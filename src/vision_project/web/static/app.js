const $ = (id) => document.getElementById(id);
const canvas = $("video"), pen = canvas.getContext("2d"), svg = $("overlay");
let config, rules = [], lastEvent = 0, lastReview = 0, session = null, closed = null, state = {}, events = [];
let frozen = false, draft = null, saving, lastPanel = -1000;

// --- small helpers ---------------------------------------------------------

function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

function toast(message) {
  $("toast").textContent = message;
  $("toast").hidden = !message;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => ($("toast").hidden = true), 7000);
}

async function api(method, path, body) {
  const options = { method };
  if (body instanceof Blob) options.body = body;
  else if (body) {
    options.body = JSON.stringify(body);
    options.headers = { "Content-Type": "application/json" };
  }
  const response = await fetch(path, options);
  const data = await response.json().catch(() => ({}));
  if (response.ok) return data;
  const detail = data.detail;
  throw new Error(Array.isArray(detail) ? detail.map((d) => d.msg).join(", ") : detail || response.statusText);
}

const attempt = (action) => async (...args) => {
  try { return await action(...args); } catch (error) { toast(error.message); }
};

const clock = (t) => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}`;
const words = (type) => type.replaceAll("_", " ").replace(/^./, (c) => c.toUpperCase());

function show(watching) {
  $("home").hidden = watching;
  $("watch").hidden = !watching;
}

// --- starting and controlling a session ------------------------------------

function busy(text) {
  $("go").disabled = Boolean(text);
  $("go").textContent = text || "Start";
}

const start = attempt(async (source) => {
  if (!source) return $("source").focus();
  busy("Opening");
  try {
    const maxFps = Number($("max-fps").value) || null;
    await api("POST", "/api/session", { source, quality: $("quality").value, max_fps: maxFps });
  } finally { busy(); }
});

const openFile = attempt(async (file) => {
  if (!file) return;
  busy("Loading");
  try {
    const { source } = await api("POST", `/api/upload?name=${encodeURIComponent(file.name)}`, file);
    await start(source);
  } finally { busy(); }
});

$("start").onsubmit = (event) => { event.preventDefault(); start($("source").value.trim()); };
$("webcam").onclick = () => start("webcam");
$("pick").onclick = () => $("file").click();
$("file").onchange = (event) => { openFile(event.target.files[0]); event.target.value = ""; };
document.ondragover = (event) => { event.preventDefault(); $("home").classList.add("drop"); };
document.ondragleave = () => $("home").classList.remove("drop");
document.ondrop = (event) => {
  event.preventDefault();
  $("home").classList.remove("drop");
  openFile(event.dataTransfer.files[0]);
};

$("pause").onclick = attempt(() => api("POST", "/api/session/pause", { paused: !state.paused }));
$("stop").onclick = attempt(async () => {
  if (!state.done) return api("DELETE", "/api/session");
  if (draft) endDrawing();
  closed = session;
  show(false);
  $("source").focus();
});
$("record").onclick = attempt(() => api("POST", "/api/session/record", { on: !state.recording }));
for (const button of document.querySelectorAll(".toggle")) {
  button.onclick = () => ($("options").hidden = !$("options").hidden);
}

document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && draft) endDrawing();
  if (event.key === "Enter" && draft) { event.preventDefault(); finishDrawing(); }
  if (event.key === " " && event.target === document.body && !$("watch").hidden) {
    event.preventDefault();
    $("pause").click();
  }
});

for (const button of document.querySelectorAll("[data-name]")) {
  button.onclick = attempt(async () => {
    const response = await fetch(`/api/export/${button.dataset.name}`);
    if (!response.ok) throw new Error((await response.json()).detail);
    const url = URL.createObjectURL(await response.blob());
    el("a", { href: url, download: button.dataset.name }).click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });
}

// --- live stream -----------------------------------------------------------

function connect() {
  const socket = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  const next = () => socket.readyState === 1 && socket.send(JSON.stringify({ event: lastEvent, review: lastReview }));
  socket.binaryType = "blob";
  socket.onopen = next;
  socket.onclose = () => setTimeout(connect, 1000);
  socket.onmessage = async ({ data }) => {
    if (typeof data === "string") {
      const message = JSON.parse(data);
      if (!message.idle) showState(message);
      if (!message.image) next();
      return;
    }
    if (!frozen) await paint(data);
    next();
  };
}

async function paint(blob) {
  const image = await createImageBitmap(blob);
  if (canvas.width !== image.width || canvas.height !== image.height) {
    canvas.width = image.width;
    canvas.height = image.height;
    svg.setAttribute("viewBox", `0 0 ${image.width} ${image.height}`);
  }
  pen.drawImage(image, 0, 0);
  image.close();
}

function showState(message) {
  if (message.session !== session) {
    session = message.session;
    lastEvent = lastReview = 0;
    events = [];
    message.events = message.reviews = []; // filtered with the old session's counter: ask again from the start
    $("filter").replaceChildren(new Option("All", ""));
  }
  if (session === closed) return;
  show(true);
  if (message.error && message.error !== state.error) toast(`Analysis stopped: ${message.error}`);
  state = message;
  for (const event of message.events) {
    lastEvent = Math.max(lastEvent, event.n);
    events.push(event);
    const known = [...$("filter").options].some((option) => option.value === event.type);
    if (!known) $("filter").add(new Option(words(event.type), event.type));
  }
  for (const reviewed of message.reviews) {
    lastReview++;
    Object.assign(events.find((event) => event.n === reviewed.n) ?? {}, reviewed);
  }
  events = events.slice(-500);

  $("pause").hidden = message.done;
  $("pause").textContent = message.paused ? "Resume" : "Pause";
  $("stop").textContent = message.done ? "New video" : "Stop";
  $("record").disabled = message.done;
  $("record").textContent = message.recording ? "Stop recording" : "Record video";
  $("clock").textContent = clock(message.t ?? 0) + (message.duration ? ` / ${clock(message.duration)}` : "");

  const now = performance.now();
  if (now - lastPanel < 250) return; // often enough to follow, slow enough to read
  lastPanel = now;
  showActivity(message);
}

function showActivity({ totals, tracks = [], lines, fps, latency, detector }) {
  const alerts = tracks.flatMap((track) => track.alerts.map((alert) => {
    const { verdict } = events.findLast((event) => event.type === alert && event.track_id === track.id) ?? {};
    return `${words(alert)}: ${track.name} ${track.id}${verdict ? ` (${verdict})` : ""}`;
  }));
  $("alert").textContent = alerts.join(", ");
  $("stats").textContent = `${Math.round(fps)} FPS, ${latency ?? 0} ms, ${detector}`;
  $("counts").textContent = [
    ...Object.entries(totals).map(([name, n]) => `${name}: ${n}`),
    ...Object.entries(lines).map(([name, count]) => `${name}: ${count.in} in, ${count.out} out`),
  ].join(", ") || "Nothing counted yet";
  $("tracks").replaceChildren(...tracks.map((track) => {
    const facts = [...Object.values(track.face), config.display.show_speed ? `${track.kmh} km/h` : track.status];
    return row(`${track.name} ${track.id}`, facts.join(", "));
  }));
  const wanted = $("filter").value;
  const shown = events.filter((event) => !wanted || event.type === wanted).slice(-150).reverse();
  $("events").replaceChildren(...shown.flatMap((event) => {
    const who = [`${event.cls} ${event.track_id}`, event.zone].filter(Boolean).join(", ");
    const line = row(`${clock(event.t)} ${words(event.type)}`, who, !/^(zone|line)_/.test(event.type));
    if (!event.note) return [line];
    return [line, el("li", { className: "note", textContent: (event.verdict ? `${words(event.verdict)}: ` : "") + event.note })];
  }));
}

function row(left, right, hot = false) {
  return el("li", {}, el("span", { textContent: left, className: hot ? "hot" : "" }), el("span", { textContent: right }));
}

$("filter").onchange = () => state.totals && showActivity(state);

// --- settings --------------------------------------------------------------

function save() {
  clearTimeout(saving);
  saving = setTimeout(async () => {
    try { await api("PUT", "/api/config", config); } catch (error) {
      toast(error.message);
      await loadConfig();
    }
  }, 200);
}

function check(text, checked, onchange) {
  const box = el("input", { type: "checkbox", checked });
  box.onchange = () => { onchange(box.checked); save(); };
  return el("label", {}, box, text);
}

function toggle(list, value, on) {
  const rest = list.filter((item) => item !== value);
  return on ? [...rest, value] : rest;
}

async function loadConfig() {
  const data = await api("GET", "/api/config");
  ({ config, rules } = data);
  $("conf").value = config.model.confidence;
  $("conf-out").textContent = `${Math.round(config.model.confidence * 100)}%`;
  for (const name of ["speed", "trails", "confidence"]) $(`show-${name}`).checked = config.display[`show_${name}`];
  $("review").checked = config.review.enabled;
  $("backend").replaceChildren(...data.backends.map((b) => new Option(b === "auto" ? "Automatic" : b, b)));
  $("backend").value = config.model.backend;
  $("imgsz").value = config.model.imgsz;
  $("face-notice").textContent = data.face_notice;
  $("classes").replaceChildren(...Object.entries(config.classes).map(([id, info]) =>
    check(info.name, !config.hidden_classes.includes(+id), (on) => {
      config.hidden_classes = toggle(config.hidden_classes, +id, !on);
    })));
  $("rules").replaceChildren(...rules.map((rule) =>
    check(words(rule), config.behavior.enabled.includes(rule), (on) => {
      config.behavior.enabled = toggle(config.behavior.enabled, rule, on);
    })));
  $("faces").replaceChildren(...["age", "gender", "emotion"].map((name) =>
    check(words(name), config.faces.enabled && config.faces.attributes.includes(name), (on) => {
      config.faces.attributes = toggle(config.faces.enabled ? config.faces.attributes : [], name, on);
      config.faces.enabled = config.faces.attributes.length > 0;
    })));
  showShapes();
}

$("conf").oninput = () => {
  config.model.confidence = +$("conf").value;
  $("conf-out").textContent = `${Math.round(config.model.confidence * 100)}%`;
  save();
};
$("review").onchange = () => { config.review.enabled = $("review").checked; save(); };
for (const name of ["speed", "trails", "confidence"]) {
  $(`show-${name}`).onchange = (event) => { config.display[`show_${name}`] = event.target.checked; save(); };
}
$("backend").onchange = () => { config.model.backend = $("backend").value; save(); };
$("imgsz").onchange = () => { config.model.imgsz = +$("imgsz").value; save(); };

// --- zones, lines and calibration ------------------------------------------

const HINTS = {
  zone: "Click the corners, then press Enter",
  line: "Click both ends of the line",
  cal: "Click near left, far left, far right, near right",
};
const NEEDED = { zone: 3, line: 2, cal: 4 };

const draw = (kind) => attempt(async () => {
  if ($("watch").hidden) throw new Error("Start a video first, then draw on it");
  const response = await fetch("/api/frame.jpg");
  if (!response.ok) throw new Error("Start a video first, then draw on it");
  frozen = true;
  await paint(await response.blob());
  draft = { kind, points: [] };
  $("hint").textContent = HINTS[kind];
  $("hint").hidden = false;
  svg.style.cursor = "crosshair";
  document.activeElement.blur(); // so that Enter closes the shape instead of pressing the button
  sketch();
});

function sketch(pointer) {
  svg.replaceChildren();
  if (!draft) return;
  const unit = canvas.width / 640;
  const scale = ([x, y]) => [x * canvas.width, y * canvas.height];
  const make = (tag, attributes) => {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
    svg.append(node);
  };
  const points = [...draft.points, ...(pointer ? [pointer] : [])].map(scale).join(" ");
  make("polyline", { points, fill: "#ffffff22", stroke: "#fff", "stroke-width": 2 * unit });
  for (const [cx, cy] of draft.points.map(scale)) make("circle", { cx, cy, r: 4 * unit, fill: "#fff" });
}

function position(event) {
  const point = new DOMPoint(event.clientX, event.clientY).matrixTransform(svg.getScreenCTM().inverse());
  const unit = (value) => Math.min(1, Math.max(0, value));
  return [unit(point.x / canvas.width), unit(point.y / canvas.height)];
}

svg.onpointermove = (event) => draft && sketch(position(event));
svg.onclick = (event) => {
  if (!draft) return;
  const point = position(event), first = draft.points[0];
  const onFirst = first && Math.hypot(point[0] - first[0], point[1] - first[1]) < 0.02;
  if (draft.kind === "zone" && onFirst && draft.points.length >= 3) return finishDrawing();
  draft.points.push(point);
  sketch();
  if (draft.kind !== "zone" && draft.points.length === NEEDED[draft.kind]) finishDrawing();
};

function freeName(list, base) {
  let n = 1;
  while (list.some((item) => item.name === `${base} ${n}`)) n++;
  return `${base} ${n}`;
}

function worldPoints() {
  const w = +$("cal-w").value, d = +$("cal-d").value;
  return [[0, 0], [0, d], [w, d], [w, 0]];
}

function finishDrawing() {
  const { kind, points } = draft;
  if (points.length < NEEDED[kind]) return;
  if (kind === "zone") {
    config.zones.push({ name: freeName(config.zones, "Zone"), polygon: points, rules: [], color: "#ffffff" });
  } else if (kind === "line") {
    config.lines.push({ name: freeName(config.lines, "Line"), start: points[0], end: points[1] });
  } else {
    Object.assign(config.calibration, { image_points: points, world_points: worldPoints() });
  }
  endDrawing();
  showShapes();
  save();
}

function endDrawing() {
  draft = null;
  frozen = false;
  svg.style.cursor = "";
  $("hint").hidden = true;
  sketch();
}

$("add-zone").onclick = draw("zone");
$("add-line").onclick = draw("line");
$("add-cal").onclick = draw("cal");
$("clear-cal").onclick = () => {
  Object.assign(config.calibration, { image_points: [], world_points: [] });
  showShapes();
  save();
};
for (const id of ["cal-w", "cal-d"]) {
  $(id).onchange = () => {
    if (!config.calibration.image_points.length) return;
    config.calibration.world_points = worldPoints();
    save();
  };
}

function nameRow(list, item) {
  const input = el("input", { value: item.name, maxLength: 40, ariaLabel: "Name" });
  input.onchange = () => {
    item.name = input.value.trim() || item.name;
    input.value = item.name;
    save();
  };
  const remove = el("button", { textContent: "Delete", ariaLabel: `Delete ${item.name}` });
  remove.onclick = () => { list.splice(list.indexOf(item), 1); showShapes(); save(); };
  return el("div", { className: "name" }, input, remove);
}

function showShapes() {
  const zones = config.zones.map((zone) => el("div", { className: "item" },
    nameRow(config.zones, zone),
    el("div", { className: "checks" }, ...rules.map((rule) =>
      check(words(rule), zone.rules.includes(rule), (on) => { zone.rules = toggle(zone.rules, rule, on); })))));
  $("shapes").replaceChildren(...zones, ...config.lines.map((line) => nameRow(config.lines, line)));
  $("zone-help").hidden = !zones.length;
  const set = config.calibration.image_points.length > 0;
  $("clear-cal").hidden = !set;
  $("cal-state").textContent = set
    ? "Speeds are measured on the ground."
    : "Speeds are estimated from object size. For real ones, mark a rectangle of known size on the ground.";
}

await loadConfig();
connect();
