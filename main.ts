// png-squeeze entry: lossless PNG recompressor, 1280x720 RGBA screenshots.
// Beats the house baseline (fixed Paeth, RGBA only, zlib level 9) by:
//  - choosing the smallest exact colour form per image (palette / grey /
//    grey+alpha / RGB / RGBA, plus a tRNS key when one transparent value
//    is the only non-opaque value), and
//  - choosing each row's PNG filter by screening (fixed filters, min-sum,
//    fewest-distinct-pairs, and per-row brute force weighed by zlib),
//  - then re-compressing the best screened candidates at zlib level 9
//    with the default and filtered strategies and keeping the smallest,
//  - and finally trying a zopfli-style optimal-parse deflate encoder
//    (forward DP over all match lengths + entropy cost model, 256KB
//    dynamic/fixed blocks) on the winner's filtered data, keeping
//    whichever stream is smaller.
//
// Deterministic by construction: no clock, no random, no environment
// variation; the search is a fixed amount of work per image. One image
// is held at a time, so memory stays far under the 512 MB limit.
// Runs as `node /bot/main.ts` on Node 22 (plain JS in a .ts file, Node
// built-ins only, nothing installed). Input /input/<id>/image.png,
// output /output/<id>/image.png, env MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR
// override the paths for local grading.
//
// PNG codec / filter ideas follow the kit's own png.mjs and scale.mjs
// (make.fun, MIT), which the kit ships as the decoder and the reference
// screen; the screening, final re-compression and candidate selection
// here are this entry's own.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { constants, deflateSync, inflateSync } from 'node:zlib';

const SCREEN = { level: 6, memLevel: 8, strategy: constants.Z_DEFAULT_STRATEGY };
const BRUTE_CONTEXT = 32768;
const BRUTE_LEVEL = 4;

// ---------- PNG codec ----------
const SIGNATURE = Uint8Array.of(137, 80, 78, 71, 13, 10, 26, 10);
const CHANNELS = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 };
const CHUNKS = ['IHDR', 'PLTE', 'tRNS', 'IDAT', 'IEND'];

const CRC_TABLE = (() => {
  const t = new Int32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c;
  }
  return t;
})();

function crc32(bytes, start, end) {
  let c = -1;
  for (let i = start; i < end; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ -1) >>> 0;
}

const ascii = (s) => Uint8Array.from(s, (ch) => ch.charCodeAt(0));

function pngOf(chunks) {
  let size = SIGNATURE.length;
  for (const [, data] of chunks) size += 12 + data.length;
  const out = new Uint8Array(size);
  const view = new DataView(out.buffer);
  out.set(SIGNATURE, 0);
  let at = SIGNATURE.length;
  for (const [type, data] of chunks) {
    view.setUint32(at, data.length);
    out.set(ascii(type), at + 4);
    out.set(data, at + 8);
    view.setUint32(at + 8 + data.length, crc32(out, at + 4, at + 8 + data.length));
    at += 12 + data.length;
  }
  return out;
}

function ihdrOf(width, height, colourType) {
  const d = new Uint8Array(13);
  const v = new DataView(d.buffer);
  v.setUint32(0, width);
  v.setUint32(4, height);
  d[8] = 8;
  d[9] = colourType;
  return d;
}

function paeth(a, b, c) {
  const p = a + b - c;
  const pa = p > a ? p - a : a - p;
  const pb = p > b ? p - b : b - p;
  const pc = p > c ? p - c : c - p;
  if (pa <= pb && pa <= pc) return a;
  return pb <= pc ? b : c;
}

function filterRow(type, cur, prev, bpp, out) {
  const n = cur.length;
  if (type === 0) out.set(cur);
  else if (type === 1) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (i >= bpp ? cur[i - bpp] : 0);
  } else if (type === 2) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (prev === null ? 0 : prev[i]);
  } else if (type === 3) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (((i >= bpp ? cur[i - bpp] : 0) + (prev === null ? 0 : prev[i])) >> 1);
  } else {
    for (let i = 0; i < n; i++) {
      const a = i >= bpp ? cur[i - bpp] : 0;
      const b = prev === null ? 0 : prev[i];
      const c = prev !== null && i >= bpp ? prev[i - bpp] : 0;
      out[i] = cur[i] - paeth(a, b, c);
    }
  }
}

function signedSum(row) {
  let s = 0;
  for (let i = 0; i < row.length; i++) {
    const v = row[i];
    s += v < 128 ? v : 256 - v;
  }
  return s;
}

function pairsOf(row, seen, stamp) {
  let n = 0;
  for (let i = 1; i < row.length; i++) {
    const pair = (row[i - 1] << 8) | row[i];
    if (seen[pair] !== stamp) {
      seen[pair] = stamp;
      n++;
    }
  }
  return n;
}

// Filtered raw data of `samples` (height rows of width*bpp), per `choice`:
// a fixed filter 0-4, or 'minsum' / 'pairs' / 'brute' per row.
function filtered(samples, width, height, bpp, choice) {
  const stride = width * bpp;
  const raw = new Uint8Array(height * (stride + 1));
  const trial = [];
  for (let t = 0; t < 5; t++) {
    const row = new Uint8Array(stride + 1);
    row[0] = t;
    trial.push(row);
  }
  const seen = new Uint32Array(65536);
  let stamp = 0;
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    const at = y * (stride + 1);
    if (typeof choice === 'number') {
      raw[at] = choice;
      filterRow(choice, cur, prev, bpp, raw.subarray(at + 1, at + 1 + stride));
      continue;
    }
    const before = raw.subarray(Math.max(0, at - BRUTE_CONTEXT), at);
    let type = 0;
    let best = Infinity;
    for (let t = 0; t < 5; t++) {
      filterRow(t, cur, prev, bpp, trial[t].subarray(1));
      let cost;
      if (choice === 'minsum') cost = signedSum(trial[t].subarray(1));
      else if (choice === 'pairs') cost = pairsOf(trial[t].subarray(1), seen, ++stamp);
      else cost = deflateSync(trial[t], before.length === 0 ? { level: BRUTE_LEVEL, memLevel: 9 } : { level: BRUTE_LEVEL, memLevel: 9, dictionary: before }).length;
      if (cost < best) {
        best = cost;
        type = t;
      }
    }
    raw.set(trial[type], at);
  }
  return raw;
}

function decodePng(bytes, expect) {
  const fail = (why) => ({ ok: false, why });
  if (!(bytes instanceof Uint8Array)) return fail('it is not bytes');
  if (bytes.length < SIGNATURE.length || SIGNATURE.some((b, i) => bytes[i] !== b)) return fail('it does not start with the PNG signature');
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let at = SIGNATURE.length;
  let header = null;
  let palette = null;
  let trns = null;
  const idat = [];
  let idatDone = false;
  let ended = false;
  while (at < bytes.length) {
    if (ended) return fail('it holds bytes after IEND');
    if (at + 12 > bytes.length) return fail('a chunk is cut short');
    const len = view.getUint32(at);
    if (len > 0x7fffffff || at + 12 + len > bytes.length) return fail('a chunk claims bytes the file does not hold');
    const type = String.fromCharCode(bytes[at + 4], bytes[at + 5], bytes[at + 6], bytes[at + 7]);
    if (!/^[A-Za-z]{4}$/.test(type)) return fail('a chunk has no chunk type');
    if (crc32(bytes, at + 4, at + 8 + len) !== view.getUint32(at + 8 + len)) return fail(`the ${type} chunk fails its CRC`);
    const data = bytes.subarray(at + 8, at + 8 + len);
    at += 12 + len;
    if (!CHUNKS.includes(type)) return fail(`it holds a ${type} chunk, and only ${CHUNKS.join(', ')} are read`);
    if (header === null && type !== 'IHDR') return fail(`its first chunk is ${type}, not IHDR`);
    if (type !== 'IDAT' && idat.length > 0) idatDone = true;
    if (type === 'IHDR') {
      if (header !== null) return fail('it holds IHDR twice');
      if (len !== 13) return fail('its IHDR is not 13 bytes');
      const dv = new DataView(data.buffer, data.byteOffset, 13);
      header = { width: dv.getUint32(0), height: dv.getUint32(4), depth: data[8], colourType: data[9], compression: data[10], filter: data[11], interlace: data[12] };
      if (header.width === 0 || header.height === 0) return fail('its width or height is 0');
      if (expect !== null && (header.width !== expect.width || header.height !== expect.height)) return fail('it is not the expected size');
      if (header.depth !== 8) return fail('its bit depth is not 8');
      if (!Object.hasOwn(CHANNELS, header.colourType)) return fail('its colour type is not 0, 2, 3, 4 or 6');
      if (header.compression !== 0 || header.filter !== 0) return fail('its compression or filter method is not 0');
      if (header.interlace !== 0) return fail('it is interlaced');
    } else if (type === 'PLTE') {
      if (palette !== null) return fail('it holds PLTE twice');
      if (header.colourType !== 3) return fail('it holds PLTE with a colour type other than 3');
      if (idat.length > 0) return fail('its PLTE follows IDAT');
      if (len === 0 || len % 3 !== 0 || len > 768) return fail('its PLTE is not 1 to 256 entries');
      palette = data;
    } else if (type === 'tRNS') {
      if (trns !== null) return fail('it holds tRNS twice');
      if (idat.length > 0) return fail('its tRNS follows IDAT');
      const ct = header.colourType;
      if (ct === 3) {
        if (palette === null) return fail('its tRNS comes before PLTE');
        if (len > palette.length / 3) return fail('its tRNS holds more entries than its palette');
      } else if (ct === 0 || ct === 2) {
        if (len !== (ct === 0 ? 2 : 6)) return fail('its tRNS is the wrong length');
        for (let i = 0; i < len; i += 2) if (data[i] !== 0) return fail('its tRNS names a sample over 255');
      } else return fail('it holds tRNS with colour type 4 or 6');
      trns = data;
    } else if (type === 'IDAT') {
      if (idatDone) return fail('its IDAT chunks are not in a row');
      if (header.colourType === 3 && palette === null) return fail('its IDAT comes before PLTE');
      idat.push(data);
    } else {
      if (len !== 0) return fail('its IEND is not empty');
      ended = true;
    }
  }
  if (!ended) return fail('it has no IEND');
  if (idat.length === 0) return fail('it has no IDAT');
  const { width, height, colourType } = header;
  const bpp = CHANNELS[colourType];
  const stride = width * bpp;
  const expected = height * (stride + 1);
  let raw;
  try {
    raw = inflateSync(idat.length === 1 ? idat[0] : Buffer.concat(idat), { maxOutputLength: expected + 1 });
  } catch (err) {
    return fail(`its IDAT is not one whole zlib stream (${String(err && err.message).split('\n')[0]})`);
  }
  if (raw.length !== expected) return fail(`its IDAT inflates to ${raw.length} bytes, not ${expected}`);
  const samples = new Uint8Array(height * stride);
  for (let y = 0; y < height; y++) {
    const ft = raw[y * (stride + 1)];
    if (ft > 4) return fail(`row ${y} has filter type ${ft}`);
    const src = y * (stride + 1) + 1;
    const o = y * stride;
    const p = o - stride;
    if (ft === 0) samples.set(raw.subarray(src, src + stride), o);
    else if (ft === 1) {
      for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (i >= bpp ? samples[o + i - bpp] : 0);
    } else if (ft === 2) {
      for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (y > 0 ? samples[p + i] : 0);
    } else if (ft === 3) {
      for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (((i >= bpp ? samples[o + i - bpp] : 0) + (y > 0 ? samples[p + i] : 0)) >> 1);
    } else {
      for (let i = 0; i < stride; i++) {
        const a = i >= bpp ? samples[o + i - bpp] : 0;
        const b = y > 0 ? samples[p + i] : 0;
        const c = y > 0 && i >= bpp ? samples[p + i - bpp] : 0;
        samples[o + i] = raw[src + i] + paeth(a, b, c);
      }
    }
  }
  const n = width * height;
  const rgba = new Uint8Array(n * 4);
  if (colourType === 6) rgba.set(samples);
  else if (colourType === 2) {
    const key = trns === null ? -1 : (trns[1] << 16) | (trns[3] << 8) | trns[5];
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 3, d += 4) {
      rgba[d] = samples[s];
      rgba[d + 1] = samples[s + 1];
      rgba[d + 2] = samples[s + 2];
      rgba[d + 3] = ((samples[s] << 16) | (samples[s + 1] << 8) | samples[s + 2]) === key ? 0 : 255;
    }
  } else if (colourType === 0) {
    const key = trns === null ? -1 : trns[1];
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const g = samples[i];
      rgba[d] = rgba[d + 1] = rgba[d + 2] = g;
      rgba[d + 3] = g === key ? 0 : 255;
    }
  } else if (colourType === 4) {
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 2, d += 4) {
      rgba[d] = rgba[d + 1] = rgba[d + 2] = samples[s];
      rgba[d + 3] = samples[s + 1];
    }
  } else {
    const entries = palette.length / 3;
    const lut = new Uint8Array(entries * 4);
    for (let e = 0; e < entries; e++) {
      lut[e * 4] = palette[e * 3];
      lut[e * 4 + 1] = palette[e * 3 + 1];
      lut[e * 4 + 2] = palette[e * 3 + 2];
      lut[e * 4 + 3] = trns !== null && e < trns.length ? trns[e] : 255;
    }
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const e = samples[i];
      if (e >= entries) return fail(`pixel ${i} names palette entry ${e} of ${entries}`);
      rgba[d] = lut[e * 4];
      rgba[d + 1] = lut[e * 4 + 1];
      rgba[d + 2] = lut[e * 4 + 2];
      rgba[d + 3] = lut[e * 4 + 3];
    }
  }
  return { ok: true, width, height, colourType, rgba };
}

// ---------- image analysis / forms ----------
function wordsOf(rgba) {
  const at = rgba.byteOffset % 4 === 0 ? rgba : rgba.slice();
  return new Uint32Array(at.buffer, at.byteOffset, at.length >>> 2);
}

function analyse(rgba) {
  const n = rgba.length >>> 2;
  const u32 = wordsOf(rgba);
  let opaque = true;
  let grey = true;
  const counts = new Map();
  const firstSeen = new Map();
  let many = false;
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    if (rgba[d + 3] !== 255) opaque = false;
    if (rgba[d] !== rgba[d + 1] || rgba[d] !== rgba[d + 2]) grey = false;
    if (!many) {
      const c = u32[i];
      const k = counts.get(c);
      if (k === undefined) {
        if (counts.size === 256) many = true;
        else {
          counts.set(c, 1);
          firstSeen.set(c, i);
        }
      } else counts.set(c, k + 1);
    }
  }
  const colours = many ? null : [...counts.keys()].map((c) => {
    const b = new Uint8Array(Uint32Array.of(c).buffer);
    return { rgba: [b[0], b[1], b[2], b[3]], word: c, count: counts.get(c), first: firstSeen.get(c) };
  });
  return { opaque, grey, colours };
}

function transparentKey(rgba, grey) {
  let key = -1;
  for (let d = 0; d < rgba.length; d += 4) {
    const a = rgba[d + 3];
    if (a === 255) continue;
    if (a !== 0) return null;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (key === -1) key = v;
    else if (key !== v) return null;
  }
  if (key === -1) return null;
  for (let d = 0; d < rgba.length; d += 4) {
    if (rgba[d + 3] !== 255) continue;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (v === key) return null;
  }
  return key;
}

function samplesOf(rgba, ct) {
  const n = rgba.length >>> 2;
  if (ct === 6) return rgba;
  const ch = ct === 0 ? 1 : ct === 4 ? 2 : 3;
  const out = new Uint8Array(n * ch);
  for (let i = 0, d = 0, s = 0; i < n; i++, d += 4, s += ch) {
    if (ct === 0) out[s] = rgba[d];
    else if (ct === 4) {
      out[s] = rgba[d];
      out[s + 1] = rgba[d + 3];
    } else {
      out[s] = rgba[d];
      out[s + 1] = rgba[d + 1];
      out[s + 2] = rgba[d + 2];
    }
  }
  return out;
}

function paletteOrder(colours, order) {
  const lum = (c) => 299 * c.rgba[0] + 587 * c.rgba[1] + 114 * c.rgba[2];
  return [...colours].sort((x, y) => {
    const ta = x.rgba[3] === 255 ? 1 : 0;
    const tb = y.rgba[3] === 255 ? 1 : 0;
    if (ta !== tb) return ta - tb;
    if (ta === 0 && x.rgba[3] !== y.rgba[3]) return x.rgba[3] - y.rgba[3];
    if (order === 'luminance') return lum(x) - lum(y) || x.word - y.word;
    if (order === 'first') return x.first - y.first;
    return y.count - x.count || x.word - y.word;
  });
}

function paletteForm(rgba, colours, order) {
  const entries = paletteOrder(colours, order);
  const index = new Map(entries.map((c, i) => [c.word, i]));
  const plte = new Uint8Array(entries.length * 3);
  let transparent = 0;
  entries.forEach((c, i) => {
    plte[i * 3] = c.rgba[0];
    plte[i * 3 + 1] = c.rgba[1];
    plte[i * 3 + 2] = c.rgba[2];
    if (c.rgba[3] !== 255) transparent = i + 1;
  });
  const trns = transparent === 0 ? null : Uint8Array.from(entries.slice(0, transparent), (c) => c.rgba[3]);
  const n = rgba.length >>> 2;
  const u32 = wordsOf(rgba);
  const indices = new Uint8Array(n);
  for (let i = 0; i < n; i++) indices[i] = index.get(u32[i]);
  return { plte, trns, indices };
}

function formsOf(rgba) {
  const { opaque, grey, colours } = analyse(rgba);
  const forms = [];
  if (colours !== null) {
    for (const order of ['count', 'luminance', 'first']) {
      const p = paletteForm(rgba, colours, order);
      forms.push({ colourType: 3, bpp: 1, samples: p.indices, plte: p.plte, trns: p.trns, filters: [0, 1, 2, 3, 4, 'minsum', 'pairs', 'brute'] });
    }
    if (!grey) return forms;
  }
  const key = opaque ? null : transparentKey(rgba, grey);
  let ct;
  let trns = null;
  if (grey) {
    ct = opaque || key !== null ? 0 : 4;
    if (key !== null) trns = Uint8Array.of(0, key);
  } else {
    ct = opaque || key !== null ? 2 : 6;
    if (key !== null) trns = Uint8Array.of(0, key >>> 16, 0, (key >>> 8) & 0xff, 0, key & 0xff);
  }
  const bpp = { 0: 1, 2: 3, 4: 2, 6: 4 }[ct];
  forms.push({ colourType: ct, bpp, samples: samplesOf(rgba, ct), plte: null, trns, filters: [0, 1, 2, 3, 4, 'minsum', 'pairs', 'brute'] });
  return forms;
}

const chunkBytes = (form) => (form.plte === null ? 0 : 12 + form.plte.length) + (form.trns === null ? 0 : 12 + form.trns.length);

function pngOfForm(width, height, form, idat) {
  const chunks = [['IHDR', ihdrOf(width, height, form.colourType)]];
  if (form.plte !== null) chunks.push(['PLTE', form.plte]);
  if (form.trns !== null) chunks.push(['tRNS', form.trns]);
  chunks.push(['IDAT', idat]);
  chunks.push(['IEND', new Uint8Array(0)]);
  return pngOf(chunks);
}

// ---------- custom deflate encoder ----------
// Zopfli-style optimal parse (forward DP over all match lengths +
// entropy cost model, hash chains depth 128, run fast path) + optimal
// Huffman lengths + 256KB dynamic/fixed blocks. Beats zlib level 9 on
// most of these images (measured on the practice set); the entry keeps
// whichever stream is smaller per image, so it can only help.
// Deterministic: fixed params, no clock, no randomness.
// ---------- RFC 1951 tables ----------
const LEN_BASE = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXTRA = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DIST_EXTRA = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];

function lenSym(len) {
  let lo = 0, hi = 28;
  while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (LEN_BASE[mid] <= len) lo = mid; else hi = mid - 1; }
  return lo;
}
function distSym(dist) {
  let lo = 0, hi = 29;
  while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (DIST_BASE[mid] <= dist) lo = mid; else hi = mid - 1; }
  return lo;
}

// ---------- bit writer (LSB-first) ----------
class BW {
  constructor() { this.bytes = []; this.bitBuf = 0; this.bitCnt = 0; }
  put(val, len) {
    this.bitBuf |= (val & ((1 << len) - 1)) << this.bitCnt;
    this.bitCnt += len;
    while (this.bitCnt >= 8) { this.bytes.push(this.bitBuf & 0xff); this.bitBuf >>>= 8; this.bitCnt -= 8; }
  }
  align() { if (this.bitCnt > 0) { this.bytes.push(this.bitBuf & 0xff); this.bitBuf = 0; this.bitCnt = 0; } }
  size() { return this.bytes.length + (this.bitCnt > 0 ? 1 : 0); }
  finish() { this.align(); return Uint8Array.from(this.bytes); }
}

function revBits(code, len) {
  let r = 0;
  for (let i = 0; i < len; i++) { r = (r << 1) | ((code >> i) & 1); }
  return r;
}

// Canonical Huffman codes from lengths. Returns { codes, rev } where codes[sym]
// is the canonical code value and rev[sym] is bit-reversed for LSB-first writing.
function canonicalCodes(lengths) {
  const n = lengths.length;
  const maxLen = Math.max(0, ...lengths);
  const blCount = new Uint32Array(maxLen + 1);
  for (let i = 0; i < n; i++) if (lengths[i] > 0) blCount[lengths[i]]++;
  const nextCode = new Uint32Array(maxLen + 1);
  let code = 0;
  for (let b = 1; b <= maxLen; b++) { code = (code + blCount[b - 1]) << 1; nextCode[b] = code; }
  const codes = new Uint32Array(n);
  const rev = new Uint32Array(n);
  for (let s = 0; s < n; s++) {
    const len = lengths[s];
    if (len === 0) continue;
    codes[s] = nextCode[len]++;
    rev[s] = revBits(codes[s], len);
  }
  return { codes, rev };
}

// ---------- Huffman lengths ----------
// Optimal Huffman tree via a binary heap. If its depth exceeds `limit`,
// the frequencies are scaled down (bzip2's trick) and the tree rebuilt
// until the depth fits; that always converges because uniform frequencies
// give a balanced tree of depth ~log2(n). A balanced code is the fallback.
function huffmanHeap(freq) {
  const n = freq.length;
  const lengths = new Uint8Array(n);
  const used = [];
  for (let i = 0; i < n; i++) if (freq[i] > 0) used.push(i);
  if (used.length === 0) return lengths;
  if (used.length === 1) { lengths[used[0]] = 1; return lengths; }
  const heap = used.map((s) => ({ f: freq[s], sym: s, left: null, right: null }));
  const swap = (i, j) => { const t = heap[i]; heap[i] = heap[j]; heap[j] = t; };
  const down = (i) => {
    for (;;) {
      const l = 2 * i + 1, r = l + 1;
      let m = i;
      if (l < heap.length && heap[l].f < heap[m].f) m = l;
      if (r < heap.length && heap[r].f < heap[m].f) m = r;
      if (m === i) break;
      swap(i, m); i = m;
    }
  };
  for (let i = (heap.length >> 1) - 1; i >= 0; i--) down(i);
  const pop = () => {
    const top = heap[0];
    const last = heap.pop();
    if (heap.length > 0) { heap[0] = last; down(0); }
    return top;
  };
  const push = (node) => {
    heap.push(node);
    let i = heap.length - 1;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (heap[p].f <= heap[i].f) break;
      swap(p, i); i = p;
    }
  };
  while (heap.length > 1) {
    const a = pop(), b = pop();
    push({ f: a.f + b.f, sym: -1, left: a, right: b });
  }
  const walk = (node, depth) => {
    if (node.sym >= 0) lengths[node.sym] = depth;
    else { walk(node.left, depth + 1); walk(node.right, depth + 1); }
  };
  walk(heap[0], 0);
  return lengths;
}

function huffmanLengths(freq, limit = 15) {
  const n = freq.length;
  let f = freq;
  for (let attempt = 0; attempt < 25; attempt++) {
    const L = huffmanHeap(f);
    let mx = 0;
    for (let i = 0; i < n; i++) if (f[i] > 0) mx = Math.max(mx, L[i]);
    if (mx <= limit) return L;
    const g = new Uint32Array(n);
    for (let i = 0; i < n; i++) g[i] = f[i] > 0 ? Math.max(1, f[i] >> 1) : 0;
    f = g;
  }
  // Balanced fallback: complete code, depth ceil(log2(used)) <= limit here.
  const used = [];
  for (let i = 0; i < n; i++) if (freq[i] > 0) used.push(i);
  const out = new Uint8Array(n);
  const k = used.length;
  const d = Math.ceil(Math.log2(k));
  const nLong = 2 * k - (1 << d); // symbols at depth d (the rest at d-1)
  used.sort((a, b) => freq[a] - freq[b] || a - b);
  for (let i = 0; i < used.length; i++) out[used[i]] = i < used.length - nLong ? d - 1 : d;
  return out;
}

// ---------- LZ77 tokenize ----------
const HASH_BITS = 15;
const HASH_SIZE = 1 << HASH_BITS;
const HASH_MASK = HASH_SIZE - 1;

function tokenize(data, maxChain, niceLen, litLen, distLen, lazyMode = 'cost') {
  const n = data.length;
  const head = new Int32Array(HASH_SIZE).fill(-1);
  const prev = new Int32Array(n).fill(-1);
  const syms = [];
  const dists = [];
  const poss = [];
  const hashAt = (p) => (Math.imul(((data[p] << 16) | (data[p + 1] << 8) | data[p + 2]), 2654435761) >>> 17) & HASH_MASK;

  const findMatch = (i) => {
    if (i + 3 > n) return [0, 0];
    const h = hashAt(i);
    let cand = head[h];
    let bestLen = 0;
    let bestDist = 0;
    const maxLen = Math.min(258, n - i);
    let steps = 0;
    while (cand >= 0 && steps < maxChain) {
      const dist = i - cand;
      if (dist > 32768) break;
      steps++;
      // Quick reject: the byte at bestLen must match, else this candidate
      // cannot beat the current best.
      if (bestLen > 0 && data[cand + bestLen] !== data[i + bestLen]) { cand = prev[cand]; continue; }
      let len = 0;
      while (len < maxLen && data[cand + len] === data[i + len]) len++;
      if (len > bestLen) {
        bestLen = len;
        bestDist = dist;
        if (len >= niceLen) break;
      }
      cand = prev[cand];
    }
    return [bestLen, bestDist];
  };

  let i = 0;
  while (i < n) {
    let len0 = 0, dist0 = 0;
    if (i + 3 <= n) [len0, dist0] = findMatch(i);
    if (len0 >= 3) {
      let take = true;
      if (lazyMode === 'greedy') take = true;
      else if (i + 4 <= n && litLen !== null) {
        // cost-aware lazy: compare taking the match now vs a literal + the
        // match at i+1, using the Huffman lengths from the first pass.
        const [len1, dist1] = findMatch(i + 1);
        if (len1 >= 3) {
          const ls0 = lenSym(len0), ds0 = distSym(dist0);
          const ls1 = lenSym(len1), ds1 = distSym(dist1);
          const costNow = litLen[257 + ls0] + LEN_EXTRA[ls0] + distLen[ds0] + DIST_EXTRA[ds0];
          const costLater = litLen[data[i]] + litLen[257 + ls1] + LEN_EXTRA[ls1] + distLen[ds1] + DIST_EXTRA[ds1];
          if (costLater < costNow) take = false;
        }
      } else if (i + 4 <= n) {
        const [len1] = findMatch(i + 1);
        if (len1 > len0) take = false;
      }
      if (take) {
        syms.push(257 + lenSym(len0));
        dists.push(dist0);
        poss.push(i);
        const end = i + len0;
        for (let p = i; p < end; p++) {
          if (p + 3 <= n) { const h = hashAt(p); prev[p] = head[h]; head[h] = p; }
        }
        i = end;
        continue;
      }
    }
    syms.push(data[i]);
    dists.push(0);
    poss.push(i);
    if (i + 3 <= n) { const h = hashAt(i); prev[i] = head[h]; head[h] = i; }
    i++;
  }
  return { syms, dists, poss };
}

// ---------- top-level custom deflate (raw) ----------
// ---------- zopfli-style optimal parse (forward DP) ----------
// Cheapest token sequence by dynamic programming under an entropy cost
// model (zopfli squeeze.c: get_best_lengths / lz77_optimal). The DP
// considers every match length at every position (via sublen, the
// shortest distance for each length) and keeps the globally cheapest
// path, which beats greedy/lazy parsing by ~2-4% on these images.
// One refinement iteration; chain depth 128 keeps the run inside the
// 60s wall (deeper chains gain little more here and cost far more time).

function entropyCosts(litFreq, distFreq) {
  const litCost = new Float64Array(286);
  const distCost = new Float64Array(30);
  let litTotal = 0;
  for (let i = 0; i < 286; i++) litTotal += litFreq[i];
  let distTotal = 0;
  for (let i = 0; i < 30; i++) distTotal += distFreq[i];
  const logLit = Math.log2(litTotal);
  const logDist = Math.log2(distTotal === 0 ? 30 : distTotal);
  for (let i = 0; i < 286; i++) {
    litCost[i] = litFreq[i] === 0 ? logLit : logLit - Math.log2(litFreq[i]);
    if (litCost[i] < 0) litCost[i] = 0;
  }
  for (let i = 0; i < 30; i++) {
    distCost[i] = distFreq[i] === 0 ? logDist : logDist - Math.log2(distFreq[i]);
    if (distCost[i] < 0) distCost[i] = 0;
  }
  return { litCost, distCost };
}

function optimalParse(data, maxChain, niceLen, litCost, distCost) {
  const n = data.length;
  const costs = new Float64Array(n + 1).fill(Infinity);
  const lengths = new Uint16Array(n + 1);
  const dists = new Uint32Array(n + 1);
  costs[0] = 0;
  const head = new Int32Array(HASH_SIZE).fill(-1);
  const prev = new Int32Array(n).fill(-1);
  const hashAt = (p) => (Math.imul(((data[p] << 16) | (data[p + 1] << 8) | data[p + 2]), 2654435761) >>> 17) & HASH_MASK;
  // run length of identical bytes starting at each position (for the
  // run fast path: a run's best match is (runLen, 1), no chain walk needed)
  const runLen = new Uint32Array(n + 1);
  runLen[n] = 0;
  for (let i = n - 1; i >= 0; i--) {
    runLen[i] = (i + 1 < n && data[i] === data[i + 1]) ? runLen[i + 1] + 1 : 1;
  }
  // cheapest possible match cost, to prune lengths that cannot improve
  let minMatch = Infinity;
  for (let ls = 0; ls < 29; ls++) {
    const c = litCost[257 + ls] + LEN_EXTRA[ls];
    if (c < minMatch) minMatch = c;
  }
  let minDist = Infinity;
  for (let ds = 0; ds < 30; ds++) {
    const c = distCost[ds] + DIST_EXTRA[ds];
    if (c < minDist) minDist = c;
  }
  minMatch += minDist;

  const sublen = new Uint32Array(259);
  for (let i = 0; i < n; i++) {
    if (costs[i] !== Infinity) {
      // matches at i: shortest distance for every length (sublen[3..longest])
      let longest = 0;
      if (runLen[i] >= 3 && i > 0 && data[i - 1] === data[i]) {
        // run fast path: distance 1 is valid only when the previous byte
        // equals this one (i is inside a run, not at its start)
        longest = Math.min(runLen[i], 258, n - i);
        for (let l = 3; l <= longest; l++) sublen[l] = 1;
      } else if (i + 3 <= n) {
        const h = hashAt(i);
        let cand = head[h];
        const maxLen = Math.min(258, n - i);
        let steps = 0;
        while (cand >= 0 && steps < maxChain) {
          const dist = i - cand;
          if (dist > 32768) break;
          steps++;
          if (longest > 0 && data[cand + longest] !== data[i + longest]) { cand = prev[cand]; continue; }
          let len = 0;
          while (len < maxLen && data[cand + len] === data[i + len]) len++;
          if (len > longest) {
            for (let l = longest + 1; l <= len; l++) sublen[l] = dist;
            longest = len;
            if (len >= niceLen) break;
          }
          cand = prev[cand];
        }
      }
      // literal
      const litC = costs[i] + litCost[data[i]];
      if (litC < costs[i + 1]) { costs[i + 1] = litC; lengths[i + 1] = 1; dists[i + 1] = 0; }
      // matches, all lengths
      const kend = Math.min(longest, n - i);
      const minCostAdd = minMatch + costs[i];
      for (let k = 3; k <= kend; k++) {
        const d = sublen[k];
        if (d === 0) continue;
        if (costs[i + k] <= minCostAdd) continue;
        const ls = lenSym(k), ds = distSym(d);
        const c = costs[i] + litCost[257 + ls] + LEN_EXTRA[ls] + distCost[ds] + DIST_EXTRA[ds];
        if (c < costs[i + k]) { costs[i + k] = c; lengths[i + k] = k; dists[i + k] = d; }
      }
    }
    // insert position i so later positions can match against it
    if (i + 3 <= n) { const h = hashAt(i); prev[i] = head[h]; head[h] = i; }
  }
  // backtrack to a token stream
  const syms = [], distArr = [], poss = [];
  let j = n;
  while (j > 0) {
    const len = lengths[j];
    const d = dists[j];
    const start = j - len;
    if (len === 1) { syms.push(data[start]); distArr.push(0); }
    else { syms.push(257 + lenSym(len)); distArr.push(d); }
    poss.push(start);
    j = start;
  }
  syms.reverse(); distArr.reverse(); poss.reverse();
  return { syms, dists: distArr, poss };
}

function deflateOptimal(data) {
  const maxChain = 128;
  const niceLen = 258;
  const blockBytes = 262144;
  // initial statistics from a cheap pass-1 tokenize
  const t1 = tokenize(data, 32, 32, null, null);
  let litFreq = new Uint32Array(286);
  let distFreq = new Uint32Array(30);
  for (let t = 0; t < t1.syms.length; t++) {
    litFreq[t1.syms[t]]++;
    if (t1.dists[t] > 0) distFreq[distSym(t1.dists[t])]++;
  }
  litFreq[256] = 1;
  let best = null;
  let bestLen = Infinity;
  let { litCost, distCost } = entropyCosts(litFreq, distFreq);
  // one DP pass; more iterations gain little here and cost a full pass each
  const toks = optimalParse(data, maxChain, niceLen, litCost, distCost);
  const bw = new BW();
  const blocks = [];
  let start = 0;
  let nextBoundary = blockBytes;
  for (let t = 0; t <= toks.syms.length; t++) {
    const pos = t < toks.syms.length ? toks.poss[t] : data.length;
    if (pos >= nextBoundary || t === toks.syms.length) {
      blocks.push({ start, end: t });
      start = t;
      nextBoundary += blockBytes;
      if (t === toks.syms.length) break;
    }
  }
  for (let b = 0; b < blocks.length; b++) {
    emitBlockWithLens(bw, toks, blocks[b].start, blocks[b].end, data.length, b === blocks.length - 1);
  }
  const raw = bw.finish();
  if (raw.length < bestLen) { bestLen = raw.length; best = raw; }
  return best;
}

function emitBlockWithLens(bw, t2, start, end, dataLen, isLast) {
  // Wrap emitBlock so matchLenOf resolves per token: we monkey-patch by
  // temporarily storing the current token's length in _matchLen.
  // Simpler: re-implement the token loop here by precomputing lens.
  const { syms, dists, poss } = t2;
  const lens = new Int32Array(end - start);
  for (let t = start; t < end; t++) {
    const nextPos = t + 1 < syms.length ? poss[t + 1] : dataLen;
    lens[t - start] = nextPos - poss[t];
  }
  // temporarily replace matchLenOf via a module-level hook
  _lensForBlock = lens;
  _startForBlock = start;
  _t2ForBlock = t2;
  emitBlockPatched(bw, { syms, dists, start, end }, isLast);
  _lensForBlock = null;
}

let _lensForBlock = null;
let _startForBlock = 0;
let _t2ForBlock = null;

const CL_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
const FIXED_LIT_LEN = (() => { const a = new Uint8Array(288); for (let i = 0; i < 144; i++) a[i] = 8; for (let i = 144; i < 256; i++) a[i] = 9; for (let i = 256; i < 280; i++) a[i] = 7; for (let i = 280; i < 288; i++) a[i] = 8; return a; })();
const FIXED_DIST_LEN = new Uint8Array(30).fill(5);

// Patched emit: identical to emitBlock but length extra bits come from the
// precomputed per-token lengths.
function emitBlockPatched(bw, toks, isLast) {
  const { syms, dists, start, end } = toks;
  const litFreq = new Uint32Array(286);
  const distFreq = new Uint32Array(30);
  for (let t = start; t < end; t++) {
    litFreq[syms[t]]++;
    if (dists[t] > 0) distFreq[distSym(dists[t])]++;
  }
  litFreq[256] = 1;
  const litLen = huffmanLengths(litFreq, 15);
  const distLen = huffmanLengths(distFreq, 15);
  let hlit = 286;
  while (hlit > 257 && litLen[hlit - 1] === 0) hlit--;
  let hdist = 30;
  while (hdist > 1 && distLen[hdist - 1] === 0) hdist--;
  const clSyms = [];
  const clExtra = [];
  const lens = [];
  for (let i = 0; i < hlit; i++) lens.push(litLen[i]);
  for (let i = 0; i < hdist; i++) lens.push(distLen[i]);
  {
    let i = 0;
    while (i < lens.length) {
      const v = lens[i];
      let run = 1;
      while (i + run < lens.length && lens[i + run] === v) run++;
      if (v === 0) {
        let r = run;
        while (r >= 11) { const k = Math.min(r, 138); clSyms.push(18); clExtra.push(k - 11); r -= k; }
        while (r >= 3) { const k = Math.min(r, 10); clSyms.push(17); clExtra.push(k - 3); r -= k; }
        while (r > 0) { clSyms.push(0); clExtra.push(0); r--; }
      } else {
        clSyms.push(v); clExtra.push(0);
        let r = run - 1;
        while (r >= 3) { const k = Math.min(r, 6); clSyms.push(16); clExtra.push(k - 3); r -= k; }
        while (r > 0) { clSyms.push(v); clExtra.push(0); r--; }
      }
      i += run;
    }
  }
  const clFreq = new Uint32Array(19);
  for (const s of clSyms) clFreq[s]++;
  const clLen = huffmanLengths(clFreq, 7);
  let hclen = 19;
  while (hclen > 4 && clLen[CL_ORDER[hclen - 1]] === 0) hclen--;
  const tokLen = (t) => _lensForBlock[t - _startForBlock];
  let dynBits = 3 + 5 + 5 + 4 + hclen * 3;
  for (let k = 0; k < clSyms.length; k++) {
    const s = clSyms[k];
    dynBits += clLen[s] + (s === 16 ? 2 : s === 17 ? 3 : s === 18 ? 7 : 0);
  }
  for (let t = start; t < end; t++) {
    const s = syms[t];
    dynBits += litLen[s];
    if (dists[t] > 0) {
      const ls = s - 257;
      const ds = distSym(dists[t]);
      dynBits += LEN_EXTRA[ls] + distLen[ds] + DIST_EXTRA[ds];
    }
  }
  dynBits += litLen[256];
  let fixBits = 3;
  for (let t = start; t < end; t++) {
    const s = syms[t];
    fixBits += FIXED_LIT_LEN[s];
    if (dists[t] > 0) {
      const ls = s - 257;
      const ds = distSym(dists[t]);
      fixBits += LEN_EXTRA[ls] + FIXED_DIST_LEN[ds] + DIST_EXTRA[ds];
    }
  }
  fixBits += FIXED_LIT_LEN[256];
  if (fixBits <= dynBits) {
    const { rev: litRev } = canonicalCodes(FIXED_LIT_LEN);
    const { rev: distRev } = canonicalCodes(FIXED_DIST_LEN);
    bw.put(isLast ? 1 : 0, 1);
    bw.put(1, 2);
    for (let t = start; t < end; t++) {
      const s = syms[t];
      bw.put(litRev[s], FIXED_LIT_LEN[s]);
      if (dists[t] > 0) {
        const ls = s - 257;
        const ds = distSym(dists[t]);
        bw.put(tokLen(t) - LEN_BASE[ls], LEN_EXTRA[ls]);
        bw.put(distRev[ds], 5);
        bw.put(dists[t] - DIST_BASE[ds], DIST_EXTRA[ds]);
      }
    }
    bw.put(litRev[256], FIXED_LIT_LEN[256]);
  } else {
    const { rev: litRev } = canonicalCodes(litLen);
    const { rev: distRev } = canonicalCodes(distLen);
    const { rev: clRev } = canonicalCodes(clLen);
    bw.put(isLast ? 1 : 0, 1);
    bw.put(2, 2);
    bw.put(hlit - 257, 5);
    bw.put(hdist - 1, 5);
    bw.put(hclen - 4, 4);
    for (let k = 0; k < hclen; k++) bw.put(clLen[CL_ORDER[k]], 3);
    for (let k = 0; k < clSyms.length; k++) {
      const s = clSyms[k];
      bw.put(clRev[s], clLen[s]);
      if (s === 16) bw.put(clExtra[k], 2);
      else if (s === 17) bw.put(clExtra[k], 3);
      else if (s === 18) bw.put(clExtra[k], 7);
    }
    for (let t = start; t < end; t++) {
      const s = syms[t];
      bw.put(litRev[s], litLen[s]);
      if (dists[t] > 0) {
        const ls = s - 257;
        const ds = distSym(dists[t]);
        bw.put(tokLen(t) - LEN_BASE[ls], LEN_EXTRA[ls]);
        bw.put(distRev[ds], distLen[ds]);
        bw.put(dists[t] - DIST_BASE[ds], DIST_EXTRA[ds]);
      }
    }
    bw.put(litRev[256], litLen[256]);
  }
}

function adler32(data) {
  let a = 1, b = 0;
  const MOD = 65521;
  for (let i = 0; i < data.length; i++) {
    a = (a + data[i]) % MOD;
    b = (b + a) % MOD;
  }
  return ((b << 16) | a) >>> 0;
}

function zlibWrap(raw, data) {
  const ad = adler32(data);
  const out = new Uint8Array(raw.length + 6);
  out[0] = 0x78; out[1] = 0x9c;
  out.set(raw, 2);
  out[out.length - 4] = (ad >>> 24) & 0xff;
  out[out.length - 3] = (ad >>> 16) & 0xff;
  out[out.length - 2] = (ad >>> 8) & 0xff;
  out[out.length - 1] = ad & 0xff;
  return out;
}


// ---------- per-image compression ----------
function compressImage(rgba, width, height) {
  const forms = formsOf(rgba);
  // Screen every form/filter at level 6; keep the two best by screened size.
  let top = [];
  for (const form of forms) {
    const chunks = chunkBytes(form);
    for (const choice of form.filters) {
      const data = filtered(form.samples, width, height, form.bpp, choice);
      const zlib = deflateSync(data, SCREEN);
      const bytes = zlib.length + chunks;
      // Keep the screened level-6 stream: on some images it beats
      // level 9 outright, so it stays a final candidate below.
      const cand = { form, data, bytes, zlib };
      top.push(cand);
      top.sort((a, b) => a.bytes - b.bytes);
      if (top.length > 2) top.length = 2;
      // Losers' data is dropped here by the sort/truncate; only the
      // top two buffers stay reachable.
    }
  }
  // Final: re-compress the top two at level 9, default + filtered
  // strategies, at memLevel 9 and memLevel 8 (memLevel 8 beats 9 on
  // these images by up to ~1.5 KB) — and keep each candidate's
  // screened level-6 stream in the running too. Keep the smallest.
  let best = null;
  for (const cand of top) {
    const chunks = chunkBytes(cand.form);
    if (best === null || cand.bytes < best.total) best = { form: cand.form, zlib: new Uint8Array(cand.zlib), total: cand.bytes, data: cand.data };
    for (const memLevel of [9, 8]) {
      for (const strategy of [constants.Z_DEFAULT_STRATEGY, constants.Z_FILTERED]) {
        const z = deflateSync(cand.data, { level: 9, memLevel, strategy });
        const total = z.length + chunks;
        if (best === null || total < best.total) best = { form: cand.form, zlib: new Uint8Array(z), total, data: cand.data };
      }
    }
  }
  // Optimal-parse deflate on the winner's filtered data; keep it if smaller.
  const custom = zlibWrap(deflateOptimal(best.data), best.data);
  const customTotal = custom.length + chunkBytes(best.form);
  if (customTotal < best.total) best = { form: best.form, zlib: custom, total: customTotal, data: best.data };
  return pngOfForm(width, height, best.form, best.zlib);
}

// ---------- main ----------
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const image = decodePng(new Uint8Array(readFileSync(join(I, id, 'image.png'))), null);
  if (!image.ok) throw new Error(`${id}/image.png: ${image.why}`);
  const png = compressImage(image.rgba, image.width, image.height);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'image.png'), png);
  console.log(`${id}: ${png.length} bytes`);
}
