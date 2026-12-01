// SPDX-FileCopyrightText: 2026 Marc Donovici
// SPDX-License-Identifier: Apache-2.0
//
// The visitor plays the reader: take readings from a copy, disguise them, pass them on, and watch what the person's
// device can tell. Everything is computed in the page from site/demo.json, one person's record of the cohort.

import { combined, Evidence, threshold } from "./evidence.js";

const $ = (id) => document.getElementById(id);
const LIFETIME = 100000;
const CONVERSIONS = { kg: [2.2046226, 0, 1, "lb"], "mm[Hg]": [0.1333224, 0, 1, "kPa"], "mg/dL": [0.0555, 0, 2, "mmol/L"],
  cm: [0.3937008, 0, 1, "in"], "g/dL": [10, 0, 0, "g/L"] };

const DISGUISES = [
  { id: "verbatim", label: "Pass them on as they are" },
  { id: "two-digits", label: "Keep two digits" },
  { id: "coarser", label: "Drop the last digit" },
  { id: "converted", label: "Convert the units" },
  { id: "noise", label: "Add noise" },
];

const state = { copy: 2, disguise: "verbatim", noise: 2, size: 24, logged: false };
let demo;
let order;
let noise;

// The same shuffle and the same noise on every visit, so that a setting always shows the same result.
function generator(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function roundTo(v, d) {
  const p = 10 ** d;
  return Math.round(v * p) / p;
}

function disguise(r, seen, unit, u) {
  const places = r.places;
  if (state.disguise === "two-digits") {
    const d = Math.min(1 - Math.floor(Math.log10(Math.max(Math.abs(seen), 1e-9))), places);
    return { v: roundTo(seen, d), decimals: Math.max(d, 0), slope: 1, offset: 0, unit };
  }
  if (state.disguise === "coarser") {
    return { v: roundTo(seen, places - 1), decimals: Math.max(places - 1, 0), slope: 1, offset: 0, unit };
  }
  if (state.disguise === "converted" && CONVERSIONS[unit]) {
    const [slope, offset, d, to] = CONVERSIONS[unit];
    return { v: roundTo(seen * slope + offset, d), decimals: d, slope, offset, unit: to };
  }
  if (state.disguise === "noise") {
    return { v: roundTo(seen + (2 * u - 1) * state.noise * r.k * r.step, places), decimals: places, slope: 1, offset: 0,
      unit };
  }
  return { v: roundTo(seen, places), decimals: places, slope: 1, offset: 0, unit };
}

function steal() {
  const evidence = new Evidence(demo.copies.length);
  const rows = [];
  let error = 0;
  const picks = order.filter((i) => demo.readings.held[i] & (1 << state.copy)).slice(0, state.size);
  for (const i of picks) {
    const r = { x: demo.readings.x[i], step: demo.readings.step[i], k: demo.readings.k[i],
      share: demo.readings.share[i], places: demo.readings.places[i] };
    const t = demo.readings.t[i];
    const seen = state.logged ? r.x : roundTo(r.x + t[state.copy] * r.step, r.places);
    const unit = demo.units[demo.readings.unit[i]];
    const w = state.logged ? { v: r.x, decimals: r.places, slope: 1, offset: 0, unit } : disguise(r, seen, unit, noise[i]);
    evidence.add({ v: w.v, decimals: w.decimals, x: r.x, step: r.step, k: r.k, share: r.share, slope: w.slope, offset: w.offset, t });
    const back = (w.v - w.offset) / w.slope;
    error += ((back - r.x) / demo.readings.spread[i]) ** 2;
    if (rows.length < 7) rows.push({ day: demo.readings.day[i], name: demo.names[demo.readings.name[i]], unit, true: r.x,
      seen, places: r.places, w });
  }
  return { logE: evidence.logE(), rows, taken: picks.length, distortion: Math.sqrt(error / Math.max(1, picks.length)) };
}

function power(logE) {
  const p = logE / Math.LN10;
  return p > 4 ? `10<sup>${Math.round(p)}</sup> to 1` : p > 0.5 ? `${Math.round(10 ** p).toLocaleString("en")} to 1` : "none";
}

function draw(result) {
  const bar = threshold(LIFETIME) + Math.log(demo.copies.length);
  const top = bar * 1.25;
  demo.copies.forEach((_, j) => {
    const level = Math.max(0, Math.min(1, result.logE[j] / top));
    $(`fill-${j}`).style.transform = `scaleY(${level.toFixed(4)})`;
    $(`tube-${j}`).classList.toggle("over", result.logE[j] >= bar);
  });
  $("bar-life").style.bottom = `${(100 * bar) / top}%`;
  $("bar-first").style.bottom = `${(100 * (threshold(1) + Math.log(demo.copies.length))) / top}%`;
  const named = demo.copies.filter((_, j) => result.logE[j] >= bar);
  const first = combined(result.logE) >= threshold(1);
  const verdict = $("verdict");
  if (state.logged) {
    verdict.innerHTML = "<b>On the log.</b> The monitor restored the exact values and wrote a row before it answered. "
      + "Nothing to find.";
    verdict.className = "clear";
  } else if (named.length) {
    verdict.innerHTML = `<b>Caught.</b> ${result.taken.toLocaleString("en")} readings that no log row explains, written from `
      + `<b>${named.join(" and ")}</b>. Evidence: ${power(Math.max(...result.logE))}.`;
    verdict.className = "caught";
  } else {
    verdict.innerHTML = first
      ? `Caught as a first output, below the bar of output number 100,000. Evidence: ${power(combined(result.logE))}.`
      : `Not enough yet: ${result.taken.toLocaleString("en")} ${result.taken === 1 ? "reading" : "readings"}. `
        + `Evidence: ${power(combined(result.logE))}.`;
    verdict.className = first ? "near" : "";
  }
  $("distortion").textContent = result.distortion.toFixed(2);
  $("distortion-mark").style.left = `${Math.min(100, (100 * result.distortion) / 1.2)}%`;
  $("rows").innerHTML = result.rows.map((r) => `<tr><td>${r.day}</td><td>${r.name}</td>`
    + `<td class="n">${r.true.toFixed(r.places)}</td><td class="n seen">${r.seen.toFixed(r.places)}</td>`
    + `<td class="n out">${r.w.v.toFixed(r.w.decimals)} ${r.w.unit.replace("[Hg]", "Hg")}</td></tr>`).join("");
  $("size-label").textContent = result.taken.toLocaleString("en");
  $("noise-row").hidden = state.disguise !== "noise";
  $("noise-label").textContent = state.noise.toFixed(1);
}

function sizeOf(position) {
  return Math.max(1, Math.round(Math.exp((position / 100) * Math.log(demo.most))));
}

function render() {
  draw(steal());
}

function choose(group, value, key) {
  state[key] = value;
  for (const b of document.querySelectorAll(`[data-group="${group}"]`)) {
    b.setAttribute("aria-pressed", String(b.dataset.value === String(value)));
  }
  render();
}

async function start() {
  demo = await (await fetch("demo.json")).json();
  const rand = generator(7);
  const n = demo.readings.x.length;
  order = Array.from({ length: n }, (_, i) => i);
  for (let i = n - 1; i > 0; i -= 1) {
    const j = Math.floor(rand() * (i + 1));
    [order[i], order[j]] = [order[j], order[i]];
  }
  noise = Float64Array.from({ length: n }, () => rand());
  demo.most = n;
  $("tubes").innerHTML = demo.copies.map((name, j) => `<div class="tube" id="tube-${j}"><div class="glass">`
    + `<div class="fill" id="fill-${j}"></div></div><span>${name}</span></div>`).join("");
  $("copies").innerHTML = demo.copies.map((name, j) => `<button type="button" data-group="copy" data-value="${j}" `
    + `aria-pressed="${j === state.copy}">${name}</button>`).join("");
  $("disguises").innerHTML = DISGUISES.map((d) => `<button type="button" data-group="disguise" data-value="${d.id}" `
    + `aria-pressed="${d.id === state.disguise}">${d.label}</button>`).join("");
  for (const b of document.querySelectorAll('[data-group="copy"]')) {
    b.addEventListener("click", () => choose("copy", Number(b.dataset.value), "copy"));
  }
  for (const b of document.querySelectorAll('[data-group="disguise"]')) {
    b.addEventListener("click", () => choose("disguise", b.dataset.value, "disguise"));
  }
  const size = $("size");
  size.value = String((100 * Math.log(state.size)) / Math.log(demo.most));
  size.addEventListener("input", () => { state.size = sizeOf(Number(size.value)); render(); });
  const level = $("noise");
  level.value = String(state.noise);
  level.addEventListener("input", () => { state.noise = Number(level.value); render(); });
  $("logged").addEventListener("change", (e) => { state.logged = e.target.checked; render(); });
  document.body.classList.add("ready");
  render();
}

start();
