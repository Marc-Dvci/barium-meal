// SPDX-FileCopyrightText: 2026 Marc Donovici
// SPDX-License-Identifier: Apache-2.0
//
// The e-value of src/barium/evidence.py in the browser. tests/test_site.py runs both on the same inputs and compares
// them to nine digits.

export const ALPHA = 1e-3;
export const EPS = [0.02, 0.25, 0.7, 0.25, 0.7, 0.999, 0.999, 0.999];
export const TAU = [0.4, 0.4, 0.4, 1.5, 1.5, 0.8, 1.7, 3.0];
export const QUANTA = [1, 5, 10];

/** The log e-value that output number k of a lifetime has to reach. */
export function threshold(k) {
  return Math.log(1 / ALPHA) + Math.log(k) + Math.log(k + 1);
}

/** The rounding steps a printed number may come from: its last digit, and 5 or 10 of them when it divides. */
export function quantaOf(value, decimals) {
  const step = 10 ** -decimals;
  const units = Math.round(value / step);
  return QUANTA.filter((m) => units % m === 0).map((m) => m * step);
}

function likelihood(v, pred, quanta, reach, out) {
  let hits = 0;
  let coarsest = 0;
  for (const q of quanta) {
    if (Math.abs(v - pred) <= (q / 2) * (1 + 1e-6) + 1e-9) hits += 1;
    if (q > coarsest) coarsest = q;
  }
  const exact = hits / quanta.length;
  const d2 = (v - pred) * (v - pred);
  for (let g = 0; g < EPS.length; g += 1) {
    const tau = TAU[g] * reach;
    const gauss = Math.exp(-d2 / (2 * (tau * tau + (coarsest * coarsest) / 12)));
    out[g] = (1 - EPS[g]) * exact + EPS[g] * gauss + 1e-12;
  }
}

/**
 * log f(v | t_j) - log mean_t f(v | t) for one number: one row per copy, one column per family member.
 * A factor is {v, decimals, x, step, k, share, slope, offset, t: [shift in each copy]}; the key draws the shift uniform on
 * -k..k for a share of the readings and 0 for the rest.
 */
export function logRatios(factor) {
  const { v, decimals, x, step, k, share = 1, slope = 1, offset = 0, t } = factor;
  const quanta = quantaOf(v, decimals);
  const reach = k * step * Math.abs(slope);
  const norm = new Float64Array(EPS.length);
  const f = new Float64Array(EPS.length);
  const still = new Float64Array(EPS.length);
  likelihood(v, slope * x + offset, quanta, reach, still);
  for (let s = -k; s <= k; s += 1) {
    likelihood(v, slope * (x + s * step) + offset, quanta, reach, f);
    for (let g = 0; g < EPS.length; g += 1) norm[g] += f[g];
  }
  return t.map((tj) => {
    likelihood(v, slope * (x + tj * step) + offset, quanta, reach, f);
    return Array.from(f, (value, g) => Math.log(value)
      - Math.log((share * norm[g]) / (2 * k + 1) + (1 - share) * still[g]));
  });
}

/** Adds numbers one by one and gives the log e-value of every copy at any moment. */
export class Evidence {
  constructor(copies) {
    this.total = Array.from({ length: copies }, () => new Float64Array(EPS.length));
    this.factors = 0;
  }

  add(factor) {
    logRatios(factor).forEach((row, j) => {
      for (let g = 0; g < EPS.length; g += 1) this.total[j][g] += row[g];
    });
    this.factors += 1;
  }

  logE() {
    return this.total.map((sums) => {
      const top = Math.max(...sums);
      let mean = 0;
      for (const s of sums) mean += Math.exp(s - top);
      return top + Math.log(mean / EPS.length);
    });
  }
}

/** log of the average e-value over the copies. */
export function combined(logE) {
  const top = Math.max(...logE);
  return top + Math.log(logE.reduce((a, e) => a + Math.exp(e - top), 0) / logE.length);
}
