// ISL Sign Practice — learner UI (redesign 2026-11-27). Plain JS, no build step.
// All server text is inserted with textContent only (no HTML parsing of server data).
// This file only PRESENTS the server result: no scores, decisions or thresholds are computed here.
"use strict";

const $ = (id) => document.getElementById(id);
const COMPONENT_NAMES = { height: "Hand height", handshape: "Handshape", orientation: "Palm orientation", location: "Hand location", movement: "Movement" };
const HAND_NAMES = { dominant: "dominant hand", nondominant: "other hand" };
const DECISION = {                       // existing labels; tone only sets the colour
  possible_difference: { label: "Have a closer look", tone: "look" },
  unclear: { label: "No clear difference", tone: "neutral" },
  no_difference_detected: { label: "No difference found", tone: "ok" },
};
const HAND_BONES = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11],
  [11, 12], [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [17, 18], [18, 19], [19, 20], [0, 17]];
const PALM = [0, 1, 5, 9, 13, 17];
// MediaPipe pose indices drawn in the body view (the server sends these points, in this order: pose_points)
const POSE_BONES = [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24]];
const TIPS = new Set([4, 8, 12, 16, 20]);
const SVGNS = "http://www.w3.org/2000/svg";

const S = {                              // UI state
  file: null, previewUrl: null, result: null, comp: null,
  frame: 0, mode: "idle", hand: "dominant", view: "body", overlay: false, revealed: false, token: 0, track: true,
};

/* ------------------------------------------------------------------ helpers */
function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined && text !== null) e.textContent = text;
  return e;
}
function svg(tag, attrs, cls) {
  const e = document.createElementNS(SVGNS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (cls) e.setAttribute("class", cls);
  return e;
}
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const fmt = (t) => `${t.toFixed(1)} s`;
function setStatus(text, kind) {
  const s = $("status");
  s.textContent = text || "";
  s.dataset.kind = kind || "";
}

/* ------------------------------------------------------------------ upload view */
let LIMITS = null;

async function loadSigns() {
  try {
    const r = await fetch("/api/signs");
    const data = await r.json();
    if (!r.ok) throw new Error((data.error && data.error.message) || "The service is not available.");
    const grid = $("sign-grid");
    grid.textContent = "";
    for (const s of data.signs) {
      const lab = el("label", "sign-opt");
      const inp = el("input");
      inp.type = "radio"; inp.name = "sign"; inp.value = s.name;
      lab.append(inp, el("span", null, s.name));
      grid.append(lab);
    }
    LIMITS = data.limits;
    $("limits-hint").textContent =
      `${LIMITS.extensions.map((x) => x.slice(1).toUpperCase()).join(", ")} · up to ${Math.round(LIMITS.max_bytes / 1048576)} MB · ` +
      `${LIMITS.min_duration_s}–${LIMITS.max_duration_s} seconds`;
    $("disclaimer-full").textContent = data.disclaimer;
    const ul = $("limitations");
    ul.textContent = "";
    for (const l of data.limitations) ul.append(el("li", null, l));
    $("submit").disabled = false;
  } catch (err) {
    setStatus("Could not load the list of signs: " + err.message, "problem");
  }
}

function setFile(file) {
  S.file = file || null;
  const drop = $("drop");
  if (!file) {
    drop.classList.remove("has-file");
    $("drop-main").textContent = "";
    $("drop-main").append("Drop a video here, or ", el("span", "link", "browse"));
    return;
  }
  drop.classList.add("has-file");
  const mb = file.size / 1048576;
  $("drop-main").textContent = `${file.name}  ·  ${mb < 1 ? (file.size / 1024).toFixed(0) + " KB" : mb.toFixed(1) + " MB"}`;
  const ext = "." + (file.name.split(".").pop() || "").toLowerCase();
  if (LIMITS && !LIMITS.extensions.includes(ext)) setStatus(`This file type (${ext}) is not supported.`, "problem");
  else if (LIMITS && file.size > LIMITS.max_bytes) setStatus("This file is too large.", "problem");
  else setStatus("");
}

function initDrop() {
  const drop = $("drop"), input = $("video");
  input.addEventListener("change", () => setFile(input.files[0]));
  ["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => {
    e.preventDefault(); drop.classList.add("drag");
  }));
  ["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => {
    e.preventDefault(); drop.classList.remove("drag");
  }));
  drop.addEventListener("drop", (e) => {
    const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    if (!f) return;
    try { const dt = new DataTransfer(); dt.items.add(f); input.files = dt.files; } catch (_) { /* older browsers */ }
    setFile(f);
  });
}

function busy(on) {
  const b = $("submit");
  b.disabled = on;
  b.classList.toggle("busy", on);
  b.querySelector(".btn-label").textContent = on ? "Analysing…" : "Analyse my sign";
}

async function onSubmit(ev) {
  ev.preventDefault();
  const picked = document.querySelector('input[name="sign"]:checked');
  if (!picked) return setStatus("Please choose a sign first.", "problem");
  if (!S.file) return setStatus("Please add a video of your sign.", "problem");
  const fd = new FormData();
  fd.append("sign", picked.value);
  fd.append("video", S.file, S.file.name);
  busy(true);
  setStatus("Tracking your hands and comparing with the reference signer. This usually takes 10–30 seconds.", "busy");
  try {
    const r = await fetch("/api/analyze", { method: "POST", body: fd });
    let data = null;
    try { data = await r.json(); } catch (_) { data = null; }
    if (!r.ok || !data) {
      setStatus((data && data.error && data.error.message) || "The analysis could not be completed.", "problem");
      return;
    }
    setStatus("");
    if (S.previewUrl) URL.revokeObjectURL(S.previewUrl);
    S.previewUrl = URL.createObjectURL(S.file);
    renderResult(data);
  } catch (err) {
    setStatus("Could not reach the analysis service. Please try again.", "problem");
  } finally {
    busy(false);
  }
}

/* ------------------------------------------------------------------ result view */
function tile(key, mark, value, sub, extra) {
  const li = el("li", "tile");
  li.append(el("span", "tile-k", key));
  const v = el("span", "tile-v");
  v.append(el("span", "mark mark-" + mark, mark === "ok" ? "✓" : mark === "look" ? "!" : mark === "no" ? "✕" : "–"), el("span", null, value));
  li.append(v);
  if (extra) li.append(extra);
  if (sub) li.append(el("span", "tile-s", sub));
  return li;
}

function paceScale(sp) {
  // Visual position of the existing DTW tempo ratio on a log scale; the green zone is the configured range.
  if (sp.ratio == null || !sp.range) return null;
  const lo = Math.log(0.4), hi = Math.log(2.5);
  const pos = (x) => Math.min(100, Math.max(0, ((Math.log(x) - lo) / (hi - lo)) * 100));
  const wrap = el("div");
  const m = el("div", "pace-scale");
  m.setAttribute("role", "img");
  m.setAttribute("aria-label", `Your signing took ${sp.ratio} times as long as the reference signer's`);
  const z = el("span", "pace-zone");
  z.style.left = pos(sp.range[0]) + "%"; z.style.width = (pos(sp.range[1]) - pos(sp.range[0])) + "%";
  const ref = el("span", "pace-ref"); ref.style.left = pos(1) + "%";
  const d = el("span", "pace-dot"); d.style.left = pos(sp.ratio) + "%";
  m.append(z, ref, d);
  const ends = el("div", "pace-ends");
  ends.append(el("span", null, "faster"), el("span", null, "reference"), el("span", null, "slower"));
  wrap.append(m, ends);
  return wrap;
}

function paceView(sp) {
  switch (sp.status) {
    case "ok": return { mark: "ok", value: "Close to the reference pace", sub: null };
    case "too_fast": return { mark: "look", value: "Faster than the reference", sub: "Try signing a little slower." };
    case "too_slow": return { mark: "look", value: "Slower than the reference", sub: "Try following the reference signer's pace." };
    default: return { mark: "neutral", value: "Not measured", sub: "The pace could not be compared for this video." };
  }
}

function renderStrip(r) {
  const strip = $("strip");
  strip.textContent = "";
  const sc = r.sign_check, rec = r.recognition;
  const level = r.summary && r.summary.level;
  const other = rec && rec.status === "other_sign" ? rec.top_sign : null;
  if (level === 3) {
    strip.append(tile("Sign", "no", `Not “${r.sign}”`, other ? `Looks more like “${other}”` : "Does not match this sign"));
  } else if (level === 2) {
    strip.append(tile("Sign", "look", `“${r.sign}”, with differences`, "Some parts look different: see the feedback below"));
  } else if (level === 1) {
    strip.append(tile("Sign", "ok", `Recognised as “${r.sign}”`, rec ? `Best match among the ${rec.ranking.length} signs` : null));
  } else if (rec && rec.status === "agrees") {
    strip.append(tile("Sign", "ok", `Recognised as “${rec.top_sign}”`, `Best match among the ${rec.ranking.length} signs`));
  } else if (rec && rec.status === "other_sign") {
    strip.append(tile("Sign", "look", `Looks like “${rec.top_sign}”`, `You chose “${rec.chosen_sign}”`));
  } else if (rec) {
    strip.append(tile("Sign", "look", `Closest: “${rec.top_sign}”`, "The model is not confident"));
  } else {
    strip.append(sc.status === "consistent"
      ? tile("Sign", "ok", "Recognised", `Looks like “${r.sign}”`)
      : tile("Sign", "look", "Not sure", `May not be “${r.sign}”`));
  }
  const sp = r.speed || { status: "unknown" };
  const pv = paceView(sp);
  strip.append(tile("Signing pace", pv.mark, pv.value, pv.sub, paceScale(sp)));
  const h = r.quality.hands;
  const bad = ["dominant", "nondominant"].filter((k) => h[k].status === "not_visible_enough");
  // wording reports tracking only; it does not claim that each hand was checked for feedback
  strip.append(bad.length
    ? tile("Hand tracking", "look", bad.length === 2 ? "Hands hard to see" : "A hand was hard to see",
      "Some parts could not be checked. Keep both hands in view, with light from the front.")
    : tile("Hand tracking", "ok", "Successfully detected", null));
}

function gateInfo(r) {
  const sp = r.speed || {};
  if (r.sign_check.action === "gate") {
    const other = r.recognition && r.recognition.status === "other_sign" ? r.recognition.top_sign : null;
    return { title: other ? `This is not the “${r.sign}” sign` : `This does not look like the “${r.sign}” sign`,
      text: other ? `Your video looks more like “${other}”.` : `We are not sure this video shows “${r.sign}”.`,
      why: `The feedback compares each part of your signing with “${r.sign}”. If the video shows a different sign, ` +
        "almost every part would look different, and the feedback would point at things that are not really there. " +
        "So we hide it rather than show misleading advice.",
      todo: [`Check that you picked the sign you recorded${other ? ` (it looks like “${other}”)` : ""}.`,
        `Watch the reference signer for “${r.sign}” and compare it with your video.`,
        "Record again with your head to hips in view, hands clearly visible and light from the front."] };
  }
  if (sp.components_hidden) {
    const fast = sp.status === "too_fast";
    return { title: fast ? "You signed faster than the reference signer" : "You signed slower than the reference signer",
      text: "The hand feedback is hidden for now.",
      why: fast ? "At this pace the camera captures too few pictures of your hand to compare it reliably with the reference signer."
        : "At this pace your signing is hard to line up with the reference signer, so the comparison would not be reliable.",
      todo: [fast ? "Sign a little slower, closer to the reference signer's pace." : "Follow the reference signer's pace.",
        "Press “Play both” to see the two paces side by side.", "Upload the new video."] };
  }
  return null;
}

function renderNotice(r) {
  const g = gateInfo(r);
  $("notice").hidden = !g;
  S.revealed = !g;
  $("feedback").hidden = !!g;
  $("fb-gate").hidden = true;
  $("notice-show").hidden = false;
  setNoticeMore(false);
  if (g) {
    $("notice-title").textContent = g.title;
    $("notice-text").textContent = g.text;
    $("notice-why").textContent = g.why;
    const ul = $("notice-todo");
    ul.textContent = "";
    for (const x of g.todo) ul.append(el("li", null, x));
  }
}

function setNoticeMore(open) {
  $("notice-more").hidden = !open;
  $("notice-more-btn").setAttribute("aria-expanded", String(open));
  $("notice-more-btn").textContent = open ? "Less information" : "More information";
}

function revealAnyway() {
  S.revealed = true;
  $("feedback").hidden = false;
  $("notice-show").hidden = true;
  $("fb-gate").hidden = false;
  $("fb-gate").textContent = "Shown at your request. These results may not be meaningful for this video (see the note above).";
  setNoticeMore(false);
  renderMarks();
  $("feedback").scrollIntoView({ behavior: "smooth", block: "start" });
}

/* ---------- feedback list */
function fbRow(c) {
  const li = el("li", "fb");
  li.dataset.key = c.hand + "." + c.component;
  const d = el("details");
  const sum = el("summary");
  const exp = c.status === "experimental";
  const dec = exp ? DECISION[c.decision] : null;
  li.classList.add("fb-" + (dec ? dec.tone : "off"));
  const mk = el("span", "mark mark-" + (dec ? dec.tone : "neutral"), dec ? (dec.tone === "ok" ? "✓" : dec.tone === "look" ? "!" : "–") : "–");
  const name = el("span", "fb-name", COMPONENT_NAMES[c.component]);
  name.append(el("span", "fb-hand", "  ·  " + HAND_NAMES[c.hand]));
  const state = el("span", "fb-state", dec ? dec.label
    : c.status === "not_applicable" ? "Not analysed for this sign" : "Not checked");
  sum.append(mk, name, state, el("span", "fb-chev"));
  d.append(sum);

  const body = el("div", "fb-body");
  if (exp) {
    body.append(el("p", "fb-msg", c.message));
    if (c.hints && c.hints.length) {
      for (const h of c.hints) body.append(el("p", null, h));
    }
    if (c.tips && c.tips.length) {
      const t = el("div", "fb-try");
      t.append(el("p", "fb-try-k", "Try"));
      const ul = el("ul");
      for (const x of c.tips) ul.append(el("li", null, x));
      t.append(ul);
      body.append(t);
    }
    if (c.reference_description) {
      const m = /^Reference signer:\s*(.*)$/.exec(c.reference_description);
      const p = el("p", "fb-ref");
      if (m) { p.append("Reference signer: "); p.append(el("b", null, m[1])); } else p.textContent = c.reference_description;
      body.append(p);
    }
    const acts = el("div", "fb-actions");
    if (c.peak_time_s != null) {
      const b = el("button", "btn btn-quiet", "Show this moment");
      b.type = "button";
      b.addEventListener("click", () => goToMoment(c, true));
      acts.append(b);
    }
    if (acts.childNodes.length) body.append(acts);
    if (c.decision === "possible_difference") d.open = true;
  } else {
    body.append(el("p", null, c.reason));
  }
  d.append(body);
  li.append(d);
  return li;
}

/* hand height: a measured rule (not the model), shown like a feedback row */
const HEIGHT_STATE = {
  higher: { label: "Have a closer look", tone: "look" },
  ok: { label: "Within the reference range", tone: "ok" },
  not_measured: { label: "Not measured", tone: "neutral" },
};

function heightRow(h) {
  const li = el("li", "fb");
  li.dataset.key = h.hand + ".height";
  const st = HEIGHT_STATE[h.status];
  li.classList.add("fb-" + st.tone);
  const d = el("details");
  const sum = el("summary");
  const name = el("span", "fb-name", "Hand height");
  name.append(el("span", "fb-hand", "  ·  " + HAND_NAMES[h.hand]));
  sum.append(el("span", "mark mark-" + st.tone, st.tone === "ok" ? "✓" : st.tone === "look" ? "!" : "–"), name,
    el("span", "fb-state", st.label), el("span", "fb-chev"));
  d.append(sum);
  const body = el("div", "fb-body");
  body.append(el("p", "fb-msg", h.message));
  if (h.tip) {
    const t = el("div", "fb-try");
    t.append(el("p", "fb-try-k", "Try"));
    const ul = el("ul");
    ul.append(el("li", null, h.tip));
    t.append(ul);
    body.append(t);
  }
  const acts = el("div", "fb-actions");
  if (h.peak_time_s != null) {
    const b = el("button", "btn btn-quiet", "Show this moment");
    b.type = "button";
    b.addEventListener("click", () => goToMoment({ ...h, component: "height" }, true));
    acts.append(b);
  }
  if (acts.childNodes.length) body.append(acts);
  if (h.status === "higher") d.open = true;
  d.append(body);
  li.append(d);
  return li;
}

function renderFeedback(r) {
  const list = $("fb-list");
  list.textContent = "";
  const want = ["handshape", "orientation"];
  const order = (c) => (c.hand === "dominant" ? 0 : 10) + want.indexOf(c.component);
  const rows = r.components.filter((c) => want.includes(c.component)).sort((a, b) => order(a) - order(b));
  for (const h of r.hand_height || []) list.append(heightRow(h));
  // one compact row for a hand that is not analysed at all (same reason for both parts)
  for (const hand of ["dominant", "nondominant"]) {
    const hr = rows.filter((c) => c.hand === hand);
    if (hr.length === 2 && hr.every((c) => c.status !== "experimental") && hr[0].reason === hr[1].reason) {
      const li = fbRow({ ...hr[0], component: "handshape" });
      li.querySelector(".fb-name").firstChild.textContent = hand === "dominant" ? "Dominant hand" : "Other hand";
      li.querySelector(".fb-hand").remove();
      list.append(li);
    } else {
      for (const c of hr) list.append(fbRow(c));
    }
  }
  const ul = $("not-checked-list");
  ul.textContent = "";
  const seen = new Set();
  for (const c of r.components) {
    if (c.component !== "location" && c.component !== "movement") continue;
    if (c.status === "experimental" || seen.has(c.component)) continue;
    seen.add(c.component);
    ul.append(el("li", null, `${COMPONENT_NAMES[c.component]}: ${c.reason}`));
  }
}

/* ---------- secondary sections */
function renderMore(r) {
  const portrait = r.video.height_in > r.video.width_in;
  $("portrait-tip").hidden = !portrait;
  const ow = $("other-warnings");
  ow.textContent = "";
  const sp = r.speed || {};
  for (const w of r.warnings) {
    if (w === r.sign_check.message && r.sign_check.action === "gate") continue;   // in the notice
    if (w === sp.message && sp.components_hidden) continue;                       // in the notice
    if (/^Tip: this video is in portrait/.test(w)) continue;                       // compact line above
    ow.append(el("li", null, w));
  }

  const pd = $("pace-details");
  pd.textContent = "";
  pd.append(el("p", null, "We line up your signing with the reference signer's, moment by moment, and compare how long " +
    "the signing part lasts in each video."));
  if (sp.ratio != null) {
    pd.append(el("p", null, `Your signing: ${sp.attempt_s} s · reference signer: ${sp.reference_s} s.`));
  } else {
    pd.append(el("p", null, "For this video the pace could not be measured."));
  }
  if (sp.message) pd.append(el("p", null, sp.message));
  pd.append(el("p", null, "People naturally sign at different speeds, and this compares you with one reference signer only, " +
    "so a different pace is not a problem in itself. Very fast or very slow signing just makes the comparison less reliable."));
  pd.append(el("p", null, "Your video is never sped up or slowed down."));

  const q = $("quality");
  q.textContent = "";
  const add = (k, v) => { q.append(el("dt", null, k)); q.append(el("dd", null, v)); };
  add("Sign check", `${r.sign_check.status === "consistent" ? "matches" : "uncertain"} (score ${r.sign_check.probability})`);
  if (r.recognition) add("Recognition", `${r.recognition.message} Ranking: ${r.recognition.ranking.slice(0, 3).join(", ")}. ${r.recognition.method}`);
  add("Person visible in", `${Math.round(r.quality.pose_coverage * 100)}% of frames`);
  add("Signing found", r.quality.active_range_s ? `${r.quality.active_range_s[0]}–${r.quality.active_range_s[1]} s` : "no");
  for (const hand of ["dominant", "nondominant"]) {
    const h = r.quality.hands[hand];
    const label = { ok: "tracked well", not_visible_enough: "not visible clearly enough", not_used: "not analysed for this sign" }[h.status];
    add(hand === "dominant" ? "Dominant hand" : "Other hand", `${label} (${Math.round(h.coverage * 100)}% of signing frames)` +
      (h.reasons && h.reasons.length ? ` — ${h.reasons.join("; ")}` : ""));
  }
  add("Video", `${r.video.width_in}×${r.video.height_in}, ${r.video.fps_in} fps; analysed at ${r.video.fps_processed} fps`);
  add("Model", `${r.model.name} (${r.model.status})`);
  if (r.reference && r.reference.note) add("Reference", r.reference.note);
  if (sp.ratio != null) add("Pace", `ratio ${sp.ratio} (attempt ${sp.attempt_s} s / reference ${sp.reference_s} s, DTW)` +
    (sp.range ? `; supported range ${sp.range[0]}–${sp.range[1]}` : ""));
  add("Job", r.job_id);
  renderDevParts(r);
  $("disclaimer-full").textContent = r.disclaimer;
  const ul = $("limitations");
  ul.textContent = "";
  for (const l of r.limitations) ul.append(el("li", null, l));
}


/* developer / teacher details: raw scores and measurements, kept out of the learner's feedback */
function renderDevParts(r) {
  const box = $("dev-parts");
  box.textContent = "";
  const rows = r.components.filter((c) => c.status === "experimental");
  if (rows.length || (r.hand_height || []).length) box.append(el("p", "dev-k", "Per part"));
  for (const c of rows) {
    const tech = el("div", "dev-row");
    tech.append(el("p", "dev-name", `${COMPONENT_NAMES[c.component]} · ${HAND_NAMES[c.hand]}`));
    tech.append(el("p", null, `Model score: ${c.probability.toFixed(2)} (0 to 1, calibrated; experimental, not a grade). Decision: ${c.decision}.`));
    if (c.peak_time_s != null) {
      tech.append(el("p", null, `Moment: your video at ${c.peak_time_s.toFixed(2)} s` +
        (c.reference_time_s != null ? `, matched to the reference at ${c.reference_time_s.toFixed(2)} s (DTW).` : ".")));
    }
    if (c.checks) tech.append(el("p", null, "What the model checks: " + c.checks));
    if (c.hint_note) tech.append(el("p", null, c.hint_note));
    box.append(tech);
  }
  for (const h of r.hand_height || []) {
    const d = el("div", "dev-row");
    d.append(el("p", "dev-name", `Hand height · ${HAND_NAMES[h.hand]}`));
    if (h.peak != null && h.reference_highest != null) {
      d.append(el("p", null, `Highest point of the hand: ${(-h.peak).toFixed(2)} shoulder widths above the shoulder line; ` +
        `highest reference recording: ${(-h.reference_highest).toFixed(2)}. Flagged when more than ${h.margin.toFixed(2)} higher.`));
    } else d.append(el("p", null, `Status: ${h.status}.`));
    d.append(el("p", null, "A measurement rule, not the model: on the reference signers of our dataset (each compared with the other sessions) it flagged 2.5% of hands."));
    box.append(d);
  }
  if (rows.length) box.append(el("p", "dev-foot", "Scores come from an experimental model calibrated on synthetic (computer-generated) " +
    "examples. It has not been validated on real learners."));
}

/* ------------------------------------------------------------------ comparison */
const vA = () => $("v-att");
const vR = () => $("v-ref");

function nFrames() { return S.comp ? S.comp.attempt.n_frames : 0; }
function fpsA() { return S.comp ? S.comp.attempt.fps : 15; }
function fpsR() { return S.comp ? S.comp.reference.fps : 15; }
function refFrameFor(i) { return Math.round(S.comp.alignment[Math.min(Math.max(i, 0), S.comp.alignment.length - 1)]); }

function seek(v, t) {
  return new Promise((resolve) => {
    if (!v || !v.src || isNaN(t)) return resolve();
    const go = () => {
      const d = isFinite(v.duration) ? v.duration : t + 1;
      const target = Math.min(Math.max(0, t), Math.max(0, d - 0.02));
      if (Math.abs(v.currentTime - target) < 0.004) return resolve();
      const done = () => { v.removeEventListener("seeked", done); resolve(); };
      v.addEventListener("seeked", done);
      setTimeout(done, 400);                        // never wait forever on a slow decoder
      v.currentTime = target;
    };
    if (v.readyState >= 1) go(); else v.addEventListener("loadedmetadata", go, { once: true });
  });
}

function setLabel(i, j, matched) {
  const lab = $("track-label");
  lab.textContent = "";
  const tA = i / fpsA();
  if (j == null) { lab.append("You ", el("b", null, fmt(tA))); return; }
  lab.append("You ", el("b", null, fmt(tA)), matched ? "  ↔  reference " : "  ·  reference ",
    el("b", null, fmt(j / fpsR())), matched ? "  (matched moment)" : "  (playing side by side, not matched)");
}

function setFrame(i, opts = {}) {
  if (!S.comp) return Promise.resolve();
  i = Math.min(Math.max(0, Math.round(i)), nFrames() - 1);
  S.frame = i;
  $("scrub").value = String(i);
  $("scrub").setAttribute("aria-valuetext", `Your video at ${fmt(i / fpsA())}`);
  const j = refFrameFor(i);
  drawHands(i, j);
  setLabel(i, j, true);
  if (opts.seek === false) return Promise.resolve();
  return Promise.all([seek(vA(), (i + SEEK_OFFSET) / fpsA()), seek(vR(), (j + SEEK_OFFSET) / fpsR())]);
}

function stopPlayback() {
  S.token++;
  S.mode = "idle";
  vA().pause(); vR().pause();
  $("btn-play").setAttribute("aria-pressed", "false");
  $("btn-play").querySelector(".lbl").textContent = "Play both";
  $("btn-matched").setAttribute("aria-pressed", "false");
}

async function playBoth() {
  if (S.mode === "play") { stopPlayback(); return; }
  stopPlayback();
  const tok = S.token;
  S.mode = "play";
  $("btn-play").setAttribute("aria-pressed", "true");
  $("btn-play").querySelector(".lbl").textContent = "Pause";
  await Promise.all([seek(vA(), 0), seek(vR(), 0)]);
  if (tok !== S.token) return;
  const ps = [vA().play()];
  if (!$("ref-fig").hidden) ps.push(vR().play());
  await Promise.allSettled(ps);
  const tick = () => {
    if (tok !== S.token) return;
    const a = vA(), b = vR();
    if (S.comp) {
      const i = Math.min(nFrames() - 1, Math.floor(a.currentTime * fpsA()));
      const j = Math.min(S.comp.reference.n_frames - 1, Math.floor(b.currentTime * fpsR()));
      S.frame = i;
      $("scrub").value = String(i);
      drawHands(i, j);                              // each drawing shows what its own video shows
      setLabel(i, j, false);
    }
    const ended = a.ended && (b.ended || $("ref-fig").hidden || b.paused);
    if (ended || (a.paused && (b.paused || $("ref-fig").hidden))) { stopPlayback(); if (S.comp) setFrame(S.frame, { seek: false }); return; }
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

async function matchedReplay() {
  if (S.mode === "matched") { stopPlayback(); return; }
  stopPlayback();
  if (!S.comp) return;
  const tok = S.token;
  S.mode = "matched";
  $("btn-matched").setAttribute("aria-pressed", "true");
  const w = S.comp.attempt_window;
  const ar = S.result.quality.active_range_s;
  let a = 0, b = nFrames() - 1;
  if (w) { a = w[0]; b = w[1]; } else if (ar) { a = Math.round(ar[0] * fpsA()); b = Math.round(ar[1] * fpsA()) - 1; }
  a = Math.max(0, a - 3); b = Math.min(nFrames() - 1, b + 3);
  for (let i = a; i <= b; i++) {
    if (tok !== S.token) return;
    const t0 = performance.now();
    await setFrame(i);
    const wait = 2 * (1000 / fpsA()) - (performance.now() - t0);   // half speed
    if (wait > 0) await sleep(wait);
  }
  if (tok === S.token) stopPlayback();
}

function renderMarks() {
  const box = $("track-marks");
  box.textContent = "";
  if (!S.comp || !S.revealed) return;
  const n = nFrames();
  const items = S.result.components.filter((c) => c.status === "experimental")
    .concat((S.result.hand_height || []).filter((h) => h.status === "higher").map((h) => ({ ...h, component: "height" })));
  for (const c of items) {
    if (c.peak_time_s == null) continue;
    const f = Math.round(c.peak_time_s * fpsA());
    const b = el("button", "track-mark");
    b.type = "button";
    b.style.left = `calc(8px + (100% - 16px) * ${n > 1 ? f / (n - 1) : 0})`;
    const label = `${COMPONENT_NAMES[c.component]}, ${HAND_NAMES[c.hand]}: have a closer look`;
    b.title = label; b.setAttribute("aria-label", label);
    b.addEventListener("click", () => goToMoment(c, false));
    box.append(b);
  }
}

async function goToMoment(c, scroll) {
  stopPlayback();
  if (scroll) document.querySelector(".compare").scrollIntoView({ behavior: "smooth", block: "start" });
  if (c.hand !== S.hand && S.comp && S.comp.two_handed) setHand(c.hand);
  if (S.comp) {
    await setFrame(Math.round(c.peak_time_s * fpsA()));
  } else {                                          // no comparison data: plain seek as before
    seek(vA(), c.peak_time_s);
    if (c.reference_time_s != null) seek(vR(), c.reference_time_s);
  }
  document.querySelectorAll(".frame").forEach((f) => f.classList.add("moment"));
  setTimeout(() => document.querySelectorAll(".frame").forEach((f) => f.classList.remove("moment")), 1600);
  if (!scroll) {
    const row = document.querySelector(`.fb[data-key="${c.hand}.${c.component}"]`);
    if (row) {
      row.querySelector("details").open = true;
      row.classList.add("flash");
      setTimeout(() => row.classList.remove("flash"), 1600);
    }
  }
}


/* ---------- landmark overlay on the videos (measured MediaPipe points only; no estimated frames) */
// A video showing landmark frame k is seeked to (k + SEEK_OFFSET) / fps: frame k of the analysed 15 fps video is the
// original frame nearest to k / 15 s, so a small offset shows that frame and never the next one.
const SEEK_OFFSET = 0.2;
const OVERLAY_COLORS = { att: "#5EEAD4", ref: "#C4B5FD" };

function shownFrame(v, fps, n) {
  // presentation time of the frame on screen (requestVideoFrameCallback), else the playback position
  const t = v._mediaTime != null && v._mediaTimeAt === v.currentTime ? v._mediaTime : v.currentTime - SEEK_OFFSET / fps;
  return Math.min(n - 1, Math.max(0, Math.round(t * fps)));
}

function overlayFits(v, side) {
  // the landmarks are fractions of the analysed picture; only draw when it has the same shape as the video shown
  if (!v.videoWidth || !v.videoHeight) return false;
  const a = v.videoWidth / v.videoHeight, b = side.width / side.height;
  return Math.abs(a - b) / b < 0.03;
}

function drawOverlay(v, canvas, side, color, flip) {
  const ctx = canvas.getContext("2d");
  const W = canvas.clientWidth, H = canvas.clientHeight, dpr = window.devicePixelRatio || 1;
  if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
    canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);
  if (!S.track || !side || !overlayFits(v, side)) return false;
  const k = shownFrame(v, side.fps, side.n_frames);
  // the picture inside the element (object-fit: contain)
  const sc = Math.min(W / v.videoWidth, H / v.videoHeight);
  const pw = v.videoWidth * sc, ph = v.videoHeight * sc, ox = (W - pw) / 2, oy = (H - ph) / 2;
  const P = ([x, y]) => [ox + (flip ? 1 - x : x) * pw, oy + y * ph];
  const lw = Math.max(1.5, Math.min(3, pw / 260));
  const lines = (segs, width) => {
    ctx.lineCap = "round"; ctx.lineJoin = "round";
    for (const [w, c] of [[width + 2, "rgba(17,24,39,.55)"], [width, color]]) {
      ctx.strokeStyle = c; ctx.lineWidth = w; ctx.beginPath();
      for (const [p, q] of segs) { ctx.moveTo(p[0], p[1]); ctx.lineTo(q[0], q[1]); }
      ctx.stroke();
    }
  };
  const pose = (side.pose || [])[k];
  if (pose) {
    const at = (i) => { const n = side.pose_points.indexOf(i); return n < 0 ? null : P(pose[n]); };
    const segs = [];
    for (const [a, b] of POSE_BONES) { const p = at(a), q = at(b); if (p && q) segs.push([p, q]); }
    lines(segs, lw);
  }
  for (const role of ["dominant", "nondominant"]) {
    const pts = ((side.hands || {})[role] || [])[k];
    if (!pts) continue;
    const Q = pts.map(P);
    lines(HAND_BONES.map(([a, b]) => [Q[a], Q[b]]), lw * 0.8);
    ctx.fillStyle = color;
    for (const i of TIPS) { ctx.beginPath(); ctx.arc(Q[i][0], Q[i][1], lw * 1.1, 0, 2 * Math.PI); ctx.fill(); }
  }
  return true;
}

function drawOverlays() {
  if (!S.comp || $("view-result").hidden) return;
  const okA = drawOverlay(vA(), $("ov-att"), S.comp.attempt, OVERLAY_COLORS.att, S.comp.attempt.mirrored);
  const okR = $("ref-fig").hidden ? true : drawOverlay(vR(), $("ov-ref"), S.comp.reference, OVERLAY_COLORS.ref, false);
  const v = vA();
  const note = $("track-note");
  note.hidden = !(S.track && v.videoWidth && !okA);
  if (!note.hidden) note.textContent = "The tracking can't be drawn on this video in your browser (its picture is shaped " +
    "differently from the analysed copy). “Compare body and hand shapes side by side” below still shows it.";
  return okA && okR;
}

function watchFrames(v) {
  // redraw whenever a new picture is shown (playback, seeking, scrubbing); never changes playback
  const redraw = () => requestAnimationFrame(drawOverlays);
  if ("requestVideoFrameCallback" in HTMLVideoElement.prototype) {
    const cb = (_now, meta) => { v._mediaTime = meta.mediaTime; v._mediaTimeAt = v.currentTime; drawOverlays(); v.requestVideoFrameCallback(cb); };
    v.requestVideoFrameCallback(cb);
  } else {
    let raf = 0;
    const loop = () => { drawOverlays(); if (!v.paused && !v.ended) raf = requestAnimationFrame(loop); };
    v.addEventListener("play", () => { cancelAnimationFrame(raf); raf = requestAnimationFrame(loop); });
  }
  ["loadeddata", "seeked", "pause"].forEach((e) => v.addEventListener(e, redraw));
}

function setTracking(on) {
  S.track = on;
  $("btn-track").setAttribute("aria-pressed", String(on));
  drawOverlays();
}

/* ---------- hand drawings (measured landmarks only; nothing is filled in) */
function normHand(pts, w, h, flip) {
  if (!pts) return null;
  const P = pts.map(([x, y]) => [(flip ? 1 - x : x) * w, y * h]);
  const o = P[0];
  const s = Math.hypot(P[9][0] - o[0], P[9][1] - o[1]);   // wrist -> middle-finger knuckle
  if (!(s > 1e-6)) return null;
  const Q = P.map((p) => [(p[0] - o[0]) / s, (p[1] - o[1]) / s]);
  const cx = Q.reduce((a, q) => a + q[0], 0) / Q.length, cy = Q.reduce((a, q) => a + q[1], 0) / Q.length;
  const k = 1.05;                                           // fit the fixed view box; same scale for both people
  return Q.map((q) => [(q[0] - cx) * k, (q[1] - cy) * k]);
}

function handGroup(Q, cls) {
  const g = svg("g", {}, cls);
  g.append(svg("polygon", { points: PALM.map((i) => Q[i].join(",")).join(" ") }, "palm"));
  for (const [a, b] of HAND_BONES) {
    g.append(svg("line", { x1: Q[a][0], y1: Q[a][1], x2: Q[b][0], y2: Q[b][1] }, "bone"));
  }
  Q.forEach((q, i) => g.append(svg("circle", { cx: q[0], cy: q[1], r: TIPS.has(i) ? 0.065 : 0.045 }, "joint")));
  return g;
}

function missing(svgEl, text) {
  const t = svg("text", { x: 0, y: 0.05 }, "missing");
  t.textContent = text;
  svgEl.append(t);
}

// measured hand points of one side at frame t, or the display-only estimate for a short gap
function handAt(side, role, t) {
  const m = (side.hands[role] || [])[t];
  if (m) return { pts: m, est: false };
  const e = ((side.hands_estimated || {})[role] || [])[t];
  return e ? { pts: e, est: true } : { pts: null, est: false };
}

function drawHands(i, j) {
  if (!S.comp) return;
  if (S.view === "body") drawBody(i, j); else drawHandClose(i, j);
}

function drawHandClose(i, j) {
  const A = S.comp.attempt, R = S.comp.reference, role = S.hand;
  const ha = handAt(A, role, i), hr = handAt(R, role, j);
  const qa = normHand(ha.pts, A.width, A.height, A.mirrored);
  const qr = normHand(hr.pts, R.width, R.height, false);
  const you = $("svg-you"), ref = $("svg-ref"), both = $("svg-both");
  [you, ref, both].forEach((s) => { s.textContent = ""; });
  if (S.overlay) {
    if (qr) both.append(handGroup(qr, "ref overlay-ref" + (hr.est ? " est" : "")));
    if (qa) both.append(handGroup(qa, "you" + (ha.est ? " est" : "")));
    if (!qa && !qr) missing(both, "Not tracked in this frame");
    else if (!qa || !qr) {
      const t = svg("text", { x: 0, y: 1.55 }, "missing");
      t.textContent = !qa ? "Your hand: not tracked in this frame" : "Reference hand: not tracked in this frame";
      both.append(t);
    }
  } else {
    if (qa) you.append(handGroup(qa, "you" + (ha.est ? " est" : ""))); else missing(you, "Not tracked in this frame");
    if (qr) ref.append(handGroup(qr, "ref" + (hr.est ? " est" : ""))); else missing(ref, "Not tracked in this frame");
  }
  const capYou = qa ? "" : " (not tracked)";
  you.setAttribute("aria-label", "Your hand" + capYou);
}

/* ---------- body view: pose + both hands in the model's body units (shoulder midpoint, shoulder width) */
function bodyMapper(side, t, flip) {
  const P = (side.pose || [])[t];
  const sw = side.body && side.body.shoulder_width_px;
  if (!P || !sw) return null;
  const idx = side.pose_points, w = side.width, h = side.height;
  const px = ([x, y]) => [(flip ? 1 - x : x) * w, y * h];
  const ls = px(P[idx.indexOf(11)]), rs = px(P[idx.indexOf(12)]);
  const ox = (ls[0] + rs[0]) / 2, oy = (ls[1] + rs[1]) / 2;
  const map = (pt) => { const q = px(pt); return [(q[0] - ox) / sw, (q[1] - oy) / sw]; };
  const pose = {};
  idx.forEach((k, n) => { pose[k] = map(P[n]); });
  return { map, pose };
}

function bodyGroup(side, t, cls, flip) {
  const m = bodyMapper(side, t, flip);
  if (!m) return null;
  const g = svg("g", {}, cls);
  for (const [a, b] of POSE_BONES) {
    const p = m.pose[a], q = m.pose[b];
    if (p && q) g.append(svg("line", { x1: p[0], y1: p[1], x2: q[0], y2: q[1] }, "limb"));
  }
  const le = m.pose[7], re = m.pose[8], ls = m.pose[11], rs = m.pose[12];
  if (le && re && ls && rs) {                       // head: circle through the ears
    const r = Math.max(Math.hypot(le[0] - re[0], le[1] - re[1]) / 2, Math.hypot(ls[0] - rs[0], ls[1] - rs[1]) * 0.2);
    g.append(svg("circle", { cx: (le[0] + re[0]) / 2, cy: (le[1] + re[1]) / 2, r }, "head"));
  }
  for (const role of ["dominant", "nondominant"]) {
    const hp = handAt(side, role, t);
    if (!hp.pts) continue;
    const Q = hp.pts.map(m.map);
    const hg = svg("g", {}, "body-hand" + (hp.est ? " est" : ""));
    for (const [a, b] of HAND_BONES) hg.append(svg("line", { x1: Q[a][0], y1: Q[a][1], x2: Q[b][0], y2: Q[b][1] }, "bone"));
    Q.forEach((q, n) => { if (TIPS.has(n) || n === 0) hg.append(svg("circle", { cx: q[0], cy: q[1], r: 0.03 }, "joint")); });
    g.append(hg);
  }
  return g;
}

function drawBody(i, j) {
  const A = S.comp.attempt, R = S.comp.reference;
  const you = $("svg-body-you"), ref = $("svg-body-ref"), both = $("svg-body-both");
  [you, ref, both].forEach((s) => { s.textContent = ""; });
  if (S.overlay) {
    const gr = bodyGroup(R, j, "ref overlay-ref", false), ga = bodyGroup(A, i, "you", A.mirrored);
    if (gr) both.append(gr);
    if (ga) both.append(ga);
    if (!ga && !gr) missing(both, "Not tracked in this frame");
  } else {
    const ga = bodyGroup(A, i, "you", A.mirrored), gr = bodyGroup(R, j, "ref", false);
    if (ga) you.append(ga); else missing(you, "Not tracked in this frame");
    if (gr) ref.append(gr); else missing(ref, "Not tracked in this frame");
  }
}

function setView(v) {
  S.view = v;
  document.querySelectorAll("#view-pick .seg-btn").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.view === v)));
  const body = v === "body";
  $("body-row").hidden = !body; $("hands-row").hidden = body;
  $("body-note").hidden = !body; $("hand-note").hidden = body;
  $("hands-title").textContent = body ? "Body and hands at this moment" : "Hand shape at this moment";
  $("hand-pick").hidden = body || !(S.comp && S.comp.two_handed);
  setHand(S.hand);
}

function setHand(role) {
  S.hand = role;
  document.querySelectorAll("#hand-pick .seg-btn").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.hand === role)));
  if (S.comp) drawHands(S.frame, S.mode === "play" ? Math.floor(vR().currentTime * fpsR()) : refFrameFor(S.frame));
}

function setOverlay(on) {
  S.overlay = on;
  $("overlay-btn").setAttribute("aria-pressed", String(on));
  for (const row of ["hands-row", "body-row"]) {
    const figs = document.querySelectorAll(`#${row} .hand-fig`);
    figs[0].hidden = on; figs[1].hidden = on; figs[2].hidden = !on;
    $(row).classList.toggle("overlay", on);
  }
  setHand(S.hand);
}

function renderComparison(r) {
  stopPlayback();
  S.comp = r.comparison || null;
  const ref = r.reference;
  const hasRef = !!(ref && ref.available);
  $("ref-fig").hidden = !hasRef;
  $("stage").classList.toggle("single", !hasRef);
  const a = vA(), b = vR();
  $("v-att-msg").hidden = true; $("v-ref-msg").hidden = true;
  a.onerror = () => { $("v-att-msg").hidden = false;
    $("v-att-msg").textContent = "Your browser can't play this video format here. The analysis and the hand drawing are not affected."; };
  b.onerror = () => { $("v-ref-msg").hidden = false; $("v-ref-msg").textContent = "The reference video could not be loaded."; };
  a.src = S.previewUrl;
  b.removeAttribute("src");
  if (hasRef) b.src = ref.url;
  b.load();

  const useMatched = !!(S.comp && hasRef);
  $("transport").hidden = !S.comp;
  $("btn-matched").hidden = !useMatched;
  $("btn-track").hidden = !S.comp;
  $("track-note").hidden = true;
  [a, b].forEach((v) => { v._mediaTime = null; v._mediaTimeAt = null; });
  [$("ov-att"), $("ov-ref")].forEach((c) => { const x = c.getContext("2d"); x.clearRect(0, 0, c.width, c.height); });
  $("hands").hidden = !S.comp;
  $("hands-wrap").hidden = !S.comp;
  a.controls = !S.comp; b.controls = !S.comp;       // without comparison data: plain video controls
  if (!S.comp) { $("track-marks").textContent = ""; return; }
  const n = nFrames();
  $("scrub").max = String(n - 1);
  const ar = r.quality.active_range_s;
  const win = $("track-window");
  if (ar && n > 1) {
    const f0 = Math.round(ar[0] * fpsA()), f1 = Math.min(n - 1, Math.round(ar[1] * fpsA()) - 1);
    win.hidden = false;
    win.style.left = `calc(8px + (100% - 16px) * ${f0 / (n - 1)})`;
    win.style.width = `calc((100% - 16px) * ${(f1 - f0) / (n - 1)})`;
    win.title = "Signing part of your video";
  } else win.hidden = true;
  S.hand = "dominant";
  setOverlay(false);
  setView("body");
  renderMarks();
  // start on the first flagged moment if visible, otherwise on the middle of the signing
  const flagged = S.revealed && r.components.find((c) => c.status === "experimental" && c.peak_time_s != null);
  const start = flagged ? Math.round(flagged.peak_time_s * fpsA())
    : ar ? Math.round(((ar[0] + ar[1]) / 2) * fpsA()) : Math.floor(n / 2);
  setFrame(start);
}

function renderResult(r) {
  S.result = r;
  $("view-upload").hidden = true;
  $("view-result").hidden = false;
  $("r-sign").textContent = r.sign;
  $("r-headline").textContent = (r.summary && r.summary.headline) || "";
  renderStrip(r);
  renderNotice(r);
  renderFeedback(r);
  renderMore(r);
  renderComparison(r);
  window.scrollTo({ top: 0 });
  $("r-sign").focus({ preventScroll: true });
}

function newAttempt() {
  stopPlayback();
  $("view-result").hidden = true;
  $("view-upload").hidden = false;
  $("video").value = "";
  setFile(null);
  setStatus("");
  window.scrollTo({ top: 0 });
}

/* ------------------------------------------------------------------ wiring */
$("form").addEventListener("submit", onSubmit);
$("again").addEventListener("click", newAttempt);
$("notice-show").addEventListener("click", revealAnyway);
$("notice-more-btn").addEventListener("click", () => setNoticeMore($("notice-more").hidden));
$("btn-track").addEventListener("click", () => setTracking(!S.track));
window.addEventListener("resize", () => requestAnimationFrame(drawOverlays));
watchFrames(vA());
watchFrames(vR());
$("btn-play").addEventListener("click", playBoth);
$("btn-matched").addEventListener("click", matchedReplay);
$("btn-prev").addEventListener("click", () => { stopPlayback(); setFrame(S.frame - 1); });
$("btn-next").addEventListener("click", () => { stopPlayback(); setFrame(S.frame + 1); });
$("scrub").addEventListener("input", (e) => { if (S.mode !== "idle") stopPlayback(); setFrame(Number(e.target.value)); });
$("overlay-btn").addEventListener("click", () => setOverlay(!S.overlay));
document.querySelectorAll("#view-pick .seg-btn").forEach((b) => b.addEventListener("click", () => setView(b.dataset.view)));
document.querySelectorAll("#hand-pick .seg-btn").forEach((b) => b.addEventListener("click", () => setHand(b.dataset.hand)));
initDrop();
loadSigns();
