const $ = (id) => document.getElementById(id);

let state = null; // what the server has open
let look = null; // colors, sliders and kept dancers
let frame = 0;
let picking = false;
let playing = false;

// ---- Server ----

async function call(path, body, options = {}) {
  const response = await fetch(`/api/${path}`, {
    method: "POST",
    headers: body === undefined ? {} : { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
    ...options,
  });
  if (!response.ok) {
    const problem = await response.json().catch(() => ({}));
    throw new Error(typeof problem.detail === "string" ? problem.detail : "That didn't work. Try again.");
  }
  return response;
}

const ask = async (...args) => (await call(...args)).json();

function fail(error) {
  const offline = error instanceof TypeError;
  const message = offline ? "flat-color isn't running. Start it again in the terminal, then reload this page." : error.message;
  const start = document.body.dataset.screen === "start";
  $("error").hidden = start;
  $("error").textContent = message;
  if (start) $("start-note").textContent = message;
}

/** Run a click handler, and show what went wrong if it fails. */
const guard = (action) => async (...args) => {
  $("error").hidden = true;
  try {
    await action(...args);
  } catch (error) {
    fail(error);
  }
};

// ---- Screens ----

function show(next) {
  state = next;
  const { job, project, video } = state;
  const running = job?.state === "running";
  const failed = job?.state === "failed";

  let screen = "start";
  if (video) screen = "trim";
  if (running && job.kind === "find") screen = "finding";
  if (project) screen = state.exported ? "done" : "edit";

  const changed = document.body.dataset.screen !== screen;
  document.body.dataset.screen = screen;
  $("name").textContent = video?.name ?? "";
  $("another").hidden = running;
  document.title = video ? `${video.name} – flat-color` : "flat-color";
  if (changed) stopVideos();

  if (screen === "trim" && changed) enterTrim();
  if (screen === "finding") showFinding(job);
  if (screen === "edit") {
    if (changed) enterEdit();
    showExporting(running ? job : null);
  }
  if (screen === "done" && changed) enterDone();
  if (screen !== "edit") setPlaying(false);
  if (screen === "start") paint(state.palette[0]);
  if (failed) fail(new Error(job.error));
  if (running) setTimeout(refresh, 400);
}

async function refresh() {
  try {
    show(await (await fetch("/api/state")).json());
  } catch (error) {
    fail(error);
  }
}

function stopVideos() {
  for (const id of ["source", "finished"]) {
    $(id).pause();
    if (document.body.dataset.screen !== (id === "source" ? "trim" : "done")) $(id).removeAttribute("src");
  }
}

// ---- Color of the window ----

const light = (hex) => {
  const [r, g, b] = [1, 3, 5].map((i) => {
    const v = parseInt(hex.slice(i, i + 2), 16) / 255;
    return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
};
const inkOn = (hex) => (light(hex) > 0.18 ? "#000000" : "#ffffff");

function paint({ background, dancer }) {
  // On the black panel, use whichever of the two colors stands out more.
  const brighter = light(background) >= light(dancer) ? background : dancer;
  const accent = light(brighter) > 0.12 ? brighter : "#ffffff";
  const style = document.documentElement.style;
  style.setProperty("--ground", background);
  style.setProperty("--figure", dancer);
  style.setProperty("--on-ground", inkOn(background));
  style.setProperty("--accent", accent);
  style.setProperty("--on-accent", inkOn(accent));
}

// ---- Start ----

const openFile = guard(async (file) => {
  if (!file) return;
  $("start-note").textContent = `Opening ${file.name}`;
  const next = await ask(`video?name=${encodeURIComponent(file.name)}`, undefined, {
    body: file,
    headers: { "Content-Type": "application/octet-stream" },
  });
  $("start-note").textContent = "It stays on this computer.";
  show(next);
});

$("file").addEventListener("change", (event) => {
  openFile(event.target.files[0]);
  event.target.value = "";
});
for (const type of ["dragenter", "dragover"]) {
  addEventListener(type, (event) => {
    event.preventDefault();
    document.body.classList.toggle("dragging", document.body.dataset.screen === "start");
  });
}
addEventListener("dragleave", (event) => {
  if (!event.relatedTarget) document.body.classList.remove("dragging");
});
addEventListener("drop", (event) => {
  event.preventDefault();
  document.body.classList.remove("dragging");
  if (document.body.dataset.screen === "start") openFile(event.dataTransfer.files[0]);
});
$("another").addEventListener("click", guard(async () => show(await ask("close"))));

// ---- Trim ----

const seconds = (value) => `${value.toFixed(1)} s`;

function enterTrim() {
  const { length, id } = state.video;
  const [start, end] = state.trim;
  $("source").src = `/api/video/${id}`;
  $("source").currentTime = start;
  for (const input of [$("trim-start"), $("trim-end")]) input.max = length;
  $("trim-start").value = start;
  $("trim-end").value = end;
  document.querySelector(`[name="model"][value="sam3"]`).disabled = !state.has_sam3;
  document.querySelector(`[name="model"][value="${state.model}"]`).checked = true;
  paint(state.palette[0]);
  showTrim();
}

function trim() {
  // The last step of the slider can stop short of the very end.
  const end = Number($("trim-end").value);
  return [Number($("trim-start").value), end > state.video.length - 0.1 ? state.video.length : end];
}

function showTrim() {
  const [start, end] = trim();
  const { length } = state.video;
  $("range-text").textContent = `${seconds(end - start)}, from ${seconds(start)} to ${seconds(end)}`;
  const chosen = document.querySelector(".chosen");
  chosen.style.left = `${(start / length) * 100}%`;
  chosen.style.right = `${100 - (end / length) * 100}%`;
  const best = document.querySelector('[name="model"]:checked').value === "sam3";
  $("find-hint").textContent = state.has_sam3
    ? best
      ? `About ${Math.round((end - start) * 15)} frames to look at. Try a few seconds first.`
      : ""
    : "SAM 3 needs a Mac with an M1 chip or newer.";
}

for (const id of ["trim-start", "trim-end"]) {
  $(id).addEventListener("input", () => {
    const start = $("trim-start");
    const end = $("trim-end");
    if (Number(end.value) - Number(start.value) < 0.5) {
      if (id === "trim-start") start.value = Number(end.value) - 0.5;
      else end.value = Number(start.value) + 0.5;
    }
    $("source").pause();
    $("source").currentTime = Number($(id).value);
    showTrim();
  });
}
document.querySelectorAll('[name="model"]').forEach((input) => input.addEventListener("change", showTrim));

$("loop").addEventListener("click", () => {
  const video = $("source");
  if (!video.paused) return video.pause();
  video.currentTime = trim()[0];
  video.play().catch(() => fail(new Error("This browser can't play the original, but you can still use it.")));
});
$("source").addEventListener("timeupdate", () => {
  const [start, end] = trim();
  if (!$("source").paused && $("source").currentTime >= end) $("source").currentTime = start;
});
$("source").addEventListener("play", () => ($("loop").textContent = "Pause"));
$("source").addEventListener("pause", () => ($("loop").textContent = "Play this part"));

$("find").addEventListener("click", guard(async () => {
  const [start, end] = trim();
  const model = document.querySelector('[name="model"]:checked').value;
  $("found").removeAttribute("src");
  $("found").hidden = true;
  show(await ask("find", { start, end, model }));
}));

// ---- Finding ----

const clock = (value) => {
  if (value < 60) return `about ${Math.max(1, Math.round(value))} seconds left`;
  const minutes = Math.round(value / 60);
  return `about ${minutes} minute${minutes === 1 ? "" : "s"} left`;
};

function showProgress(bar, text, job) {
  if (job.total) {
    bar.max = job.total;
    bar.value = job.done;
  } else {
    bar.removeAttribute("value");
  }
  const left = job.seconds_left && job.done > 1 ? `, ${clock(job.seconds_left)}` : "";
  text.textContent = job.total ? `${job.done} of ${job.total} frames${left}` : "";
}

function showFinding(job) {
  $("step").textContent = job.step;
  showProgress($("find-progress"), $("find-count"), job);
  if (job.frame !== null) {
    $("found").hidden = false;
    $("found").src = `/api/found/${job.frame}`;
  }
}

document.querySelectorAll(".stop").forEach((button) =>
  button.addEventListener("click", guard(async () => show(await ask("stop")))),
);

// ---- Edit ----

const storageKey = () => `look:${state.video.id}:${state.trim.join("-")}:${state.model}`;

function savedLook() {
  try {
    return JSON.parse(localStorage.getItem(storageKey()));
  } catch {
    return null;
  }
}

function saveLook() {
  try {
    localStorage.setItem(storageKey(), JSON.stringify(look));
  } catch {
    // Private windows can refuse. The look still works, it just isn't remembered.
  }
}

function enterEdit() {
  const { project, palette } = state;
  look = {
    keep: [...project.main],
    palette: project.shots.map((_, i) => palette[i % palette.length]),
    black_shift: 0,
    lines: 1,
    shadows: "off",
    ...savedLook(),
  };
  frame = Math.min(frame, project.frames - 1);
  setPicking(false);

  document.querySelector(".crop").style.setProperty("--ratio", project.width / project.height);
  $("scrub").max = project.frames - 1;
  $("cuts").replaceChildren(
    ...project.shots.slice(1).map((start) => {
      const mark = document.createElement("i");
      mark.style.left = `calc(0.625rem + (100% - 1.25rem) * ${start / (project.frames - 1)})`;
      return mark;
    }),
  );
  $("black").value = look.black_shift;
  $("lines").value = look.lines;
  document.querySelector(`[name="shadows"][value="${look.shadows}"]`).checked = true;

  $("presets").replaceChildren(
    ...palette.map((pair, i) => {
      const button = document.createElement("button");
      button.innerHTML = `<svg viewBox="0 0 40 40" aria-hidden="true">
        <rect width="40" height="40" fill="${pair.background}" />
        <path d="M14 30h5l19 8H27z" />
        <path fill="${pair.dancer}" d="M12 31V16h-6v-4h20v4h-5v15h-4v-9h-1v9z" />
        <circle fill="${pair.dancer}" cx="16.5" cy="7" r="3.5" />
      </svg>`;
      button.ariaLabel = `Color pair ${i + 1}`;
      button.addEventListener("click", () => setColors({ ...pair }));
      return button;
    }),
  );
  goTo(frame);
}

const shotAt = (n) => state.project.shots.findLastIndex((start) => start <= n);

function goTo(n) {
  frame = n;
  $("scrub").value = n;
  const total = state.project.frames / state.project.fps;
  $("clock").textContent = `${(n / state.project.fps).toFixed(1)} / ${total.toFixed(1)}`;
  showShot();
  draw();
}

let shownShot = null;

/** Everything in the panel that depends on which shot is on screen. */
function showShot() {
  const { project } = state;
  const shot = shotAt(frame);
  const pair = look.palette[shot];
  paint(pair);
  $("background").value = pair.background;
  $("dancer").value = pair.dancer;
  const many = project.shots.length > 1;
  $("color-title").textContent = many ? `Colors in shot ${shot + 1}` : "Colors";
  $("all-shots").hidden = !many;
  state.palette.forEach((preset, i) => {
    const same = preset.background === pair.background && preset.dancer === pair.dancer;
    $("presets").children[i].ariaPressed = same;
  });

  // Skip what shows up only for a moment, unless it was picked in the video.
  const cast = project.dancers.flatMap((d, i) => (d.shot === shot && (d.lasting || look.keep.includes(i)) ? [i] : []));
  if (shownShot !== shot || $("dancers").childElementCount !== cast.length) {
    shownShot = shot;
    $("dancers").replaceChildren(
      ...cast.map((dancer, place) => {
        const label = document.createElement("label");
        const box = document.createElement("input");
        const text = document.createElement("span");
        box.type = "checkbox";
        box.dataset.dancer = dancer;
        box.addEventListener("change", () => toggle(dancer));
        text.textContent = cast.length === 1 ? "Dancer" : `Dancer ${place + 1}`;
        label.append(box, text);
        return label;
      }),
    );
  }
  for (const box of $("dancers").querySelectorAll("input")) box.checked = look.keep.includes(Number(box.dataset.dancer));
}

function change(update) {
  Object.assign(look, update);
  saveLook();
  showShot();
  draw();
}

function toggle(dancer) {
  const keep = look.keep.includes(dancer) ? look.keep.filter((d) => d !== dancer) : [...look.keep, dancer];
  change({ keep });
}

function setColors(pair) {
  const palette = [...look.palette];
  palette[shotAt(frame)] = pair;
  change({ palette });
}

$("background").addEventListener("input", (event) => setColors({ background: event.target.value, dancer: $("dancer").value }));
$("dancer").addEventListener("input", (event) => setColors({ background: $("background").value, dancer: event.target.value }));
$("all-shots").addEventListener("click", () => {
  const pair = look.palette[shotAt(frame)];
  change({ palette: look.palette.map(() => ({ ...pair })) });
});
$("black").addEventListener("input", (event) => change({ black_shift: Number(event.target.value) }));
$("lines").addEventListener("input", (event) => change({ lines: Number(event.target.value) }));
document.querySelectorAll('[name="shadows"]').forEach((input) =>
  input.addEventListener("change", () => {
    if (input.value === "real") $("shadow-note").textContent = "Looking for shadows on the floor. This takes a few seconds.";
    change({ shadows: input.value });
  }),
);

// Only one picture is asked for at a time. Anything newer waits, and replaces what was waiting.
let drawing = false;
let waiting = false;

async function draw() {
  if (drawing) {
    waiting = true;
    return;
  }
  drawing = true;
  do {
    waiting = false;
    const asked = { frame, look, view: picking ? "dancers" : "result" };
    try {
      const response = await call("frame", asked);
      const problem = response.headers.get("X-Shadow-Problem");
      if (asked.view === "result") {
        const several = state.project.shots.length > 1 ? " in this shot" : "";
        $("shadow-note").textContent = problem ? `No real shadow${several}: ${problem}. Try a made-up one.` : "";
      }
      await showPicture(await response.blob());
    } catch (error) {
      setPlaying(false);
      fail(error);
    }
  } while (waiting && document.body.dataset.screen === "edit");
  drawing = false;
}

async function showPicture(blob) {
  const old = $("picture").src;
  $("picture").src = URL.createObjectURL(blob);
  await $("picture").decode().catch(() => {});
  if (old) URL.revokeObjectURL(old);
  const cast = $("dancers").querySelectorAll(":checked").length;
  $("picture").alt = `Frame ${frame + 1}, with ${cast} dancer${cast === 1 ? "" : "s"}`;
}

// ---- Moving through the clip ----

$("scrub").addEventListener("input", (event) => {
  setPlaying(false);
  goTo(Number(event.target.value));
});

function setPlaying(on) {
  if (playing === on) return;
  playing = on;
  $("play").ariaLabel = on ? "Pause" : "Play";
  $("play").querySelector("path").setAttribute("d", on ? "M6 4h4v16H6zM14 4h4v16h-4z" : "M7 4v16l13-8z");
  if (on) run();
}

/** Keeps to real time, and skips frames it can't draw fast enough. */
async function run() {
  const { frames, fps } = state.project;
  let first = frame >= frames - 1 ? 0 : frame;
  let began = performance.now();
  while (playing) {
    let next = first + Math.floor(((performance.now() - began) / 1000) * fps);
    if (next >= frames) {
      [first, began, next] = [0, performance.now(), 0];
    }
    if (next !== frame) goTo(next);
    await new Promise(requestAnimationFrame);
    while (drawing && playing) await new Promise(requestAnimationFrame);
  }
}

$("play").addEventListener("click", () => setPlaying(!playing));
addEventListener("keydown", (event) => {
  if (document.body.dataset.screen !== "edit") return;
  const onControl = event.target.matches("input, button, label");
  if (event.key === " " && !onControl) {
    event.preventDefault();
    setPlaying(!playing);
  }
});

// ---- Picking dancers ----

function setPicking(on) {
  picking = on;
  document.body.classList.toggle("picking", on);
  $("view").ariaPressed = on;
  $("view").textContent = on ? "Back to the result" : "Pick them in the video";
}

$("view").addEventListener("click", () => {
  setPlaying(false);
  setPicking(!picking);
  draw();
});

$("picture").addEventListener("click", guard(async (event) => {
  if (!picking) return;
  const box = $("picture").getBoundingClientRect();
  const x = Math.min(1, Math.max(0, (event.clientX - box.left) / box.width));
  const y = Math.min(1, Math.max(0, (event.clientY - box.top) / box.height));
  const { dancer } = await ask("pick", { frame, x, y });
  if (dancer !== null) toggle(dancer);
}));

// ---- Export ----

function showExporting(job) {
  $("exporting").hidden = !job;
  $("export").hidden = Boolean(job);
  $("retrim").hidden = Boolean(job);
  if (job) showProgress($("export-progress"), $("export-count"), job);
}

$("export").addEventListener("click", guard(async () => {
  setPlaying(false);
  show(await ask("export", look));
}));
$("retrim").addEventListener("click", guard(async () => {
  frame = 0;
  show(await ask("trim"));
}));

function enterDone() {
  $("where").textContent = state.exported;
  $("finished").src = `/api/exported?${Date.now()}`;
  if (!navigator.platform.startsWith("Mac")) $("reveal").textContent = "Show the file";
}
$("reveal").addEventListener("click", guard(() => ask("reveal")));
$("keep-editing").addEventListener("click", guard(async () => show(await ask("edit"))));

refresh();
