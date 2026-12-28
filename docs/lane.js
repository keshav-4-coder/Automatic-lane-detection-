// Turns the model's mask into lane lines. The same method as src/inference/postprocess.py: change both together.
const MIN_ROWS = 30; // a line must be followed for this many rows, or it is noise
const MAX_JUMP = 5;  // how far from its expected place a line may be in the next row
const MAX_GAP = 12;  // rows a line may be missing before it counts as finished

/** Middles of the unbroken stretches of lane pixels in one row. */
function runs(mask, width, y) {
  const found = [];
  for (let x = 0, at = y * width; x < width; x++) {
    if (!mask[at + x]) continue;
    const first = x;
    while (x + 1 < width && mask[at + x + 1]) x++;
    found.push((first + x) / 2);
  }
  return found;
}

/**
 * Follows each line upwards, row by row. Lines meet near the horizon, so two lines that
 * reach the same pixels both stop there; otherwise they would be fitted as one bent line.
 */
export function followLines(mask, width, height) {
  let active = [];
  const finished = [];
  for (let y = height - 1; y >= 0; y--) {
    const row = runs(mask, width, y), claims = row.map(() => []);
    for (const track of row.length ? active : []) {
      const last = track[track.length - 1], back = track[Math.max(track.length - 15, 0)];
      const slope = last.y !== back.y ? (last.x - back.x) / (last.y - back.y) : 0;
      const expected = last.x + slope * (y - last.y);
      let nearest = 0;
      row.forEach((x, i) => { if (Math.abs(x - expected) < Math.abs(row[nearest] - expected)) nearest = i; });
      if (Math.abs(row[nearest] - expected) <= MAX_JUMP) claims[nearest].push(track);
    }
    const ended = new Set(claims.filter((tracks) => tracks.length > 1).flat());
    claims.forEach((tracks, i) => { if (tracks.length === 1) tracks[0].push({ x: row[i], y }); });
    for (const track of active) if (track[track.length - 1].y - y > MAX_GAP) ended.add(track);
    finished.push(...ended);
    active = active.filter((track) => !ended.has(track));
    claims.forEach((tracks, i) => { if (!tracks.length) active.push([{ x: row[i], y }]); });
  }
  return [...finished, ...active].filter((track) => track.length >= MIN_ROWS);
}

/** Least-squares curve x = a + b*t + c*t*t, where t is y shifted and scaled to -1..1. */
export function fitCurve(track) {
  const y1 = track[0].y, y0 = track[track.length - 1].y;
  const mid = (y0 + y1) / 2, half = (y1 - y0) / 2;
  const m = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]];
  for (const { x, y } of track) {
    const t = (y - mid) / half, powers = [1, t, t * t];
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) m[r][c] += powers[r] * powers[c];
      m[r][3] += powers[r] * x;
    }
  }
  for (let p = 0; p < 3; p++) {
    for (let r = 0; r < 3; r++) {
      if (r === p) continue;
      const k = m[r][p] / m[p][p];
      for (let c = p; c < 4; c++) m[r][c] -= k * m[p][c];
    }
  }
  const [a, b, c] = m.map((row, i) => row[3] / row[i]);
  // Below the last row where the line was seen, it carries on straight.
  const x = (y) => { const t = (y - mid) / half; return t <= 1 ? a + b * t + c * t * t : a + b + c + (b + 2 * c) * (t - 1); };
  return { y0, y1, x };
}

/**
 * Finds the lane lines, the two beside the camera, and how far the camera is from the
 * middle of its lane. offset is a % of the image width; above 0 means right of the middle.
 */
export function readLanes(mask, width, height) {
  const curves = followLines(mask, width, height).map(fitCurve);
  const centre = width / 2, bottom = height - 1;
  let left = null, right = null;
  for (const curve of curves) {
    const x = curve.x(bottom);
    if (x < centre && (!left || x > left.x(bottom))) left = curve;
    if (x >= centre && (!right || x < right.x(bottom))) right = curve;
  }
  const offset = left && right ? ((centre - (left.x(bottom) + right.x(bottom)) / 2) / width) * 100 : null;
  return { curves, left, right, offset };
}

/**
 * Shrinks RGBA pixels to width by height with the same averaging filter as Pillow's resize.
 * The network was trained on Pillow's output, and a browser's own scaling loses faint lines.
 * Returns floats from 0 to 1 in the order the network wants: all red, all green, all blue.
 */
export function toModelInput(pixels, fromWidth, fromHeight, width, height) {
  const cubic = (x) => {
    x = Math.abs(x);
    return x < 1 ? (1.5 * x - 2.5) * x * x + 1 : x < 2 ? ((-0.5 * x + 2.5) * x - 4) * x + 2 : 0;
  };
  const weights = (from, to) => {
    const scale = from / to, spread = Math.max(scale, 1);
    return Array.from({ length: to }, (_, i) => {
      const middle = (i + 0.5) * scale;
      const first = Math.max(0, Math.round(middle - 2 * spread)), last = Math.min(from, Math.round(middle + 2 * spread));
      const w = Array.from({ length: last - first }, (_, k) => cubic((first + k + 0.5 - middle) / spread));
      const sum = w.reduce((a, b) => a + b, 0);
      return { first, w: w.map((v) => v / sum) };
    });
  };
  const clip = (v) => Math.max(0, Math.min(255, Math.round(v)));
  const rows = new Float32Array(width * fromHeight * 3);
  weights(fromWidth, width).forEach(({ first, w }, x) => {
    for (let y = 0; y < fromHeight; y++) {
      for (let c = 0; c < 3; c++) {
        let sum = 0;
        for (let k = 0, at = (y * fromWidth + first) * 4 + c; k < w.length; k++, at += 4) sum += pixels[at] * w[k];
        rows[(y * width + x) * 3 + c] = clip(sum);
      }
    }
  });
  const out = new Float32Array(width * height * 3);
  weights(fromHeight, height).forEach(({ first, w }, y) => {
    for (let x = 0; x < width; x++) {
      for (let c = 0; c < 3; c++) {
        let sum = 0;
        for (let k = 0, at = (first * width + x) * 3 + c; k < w.length; k++, at += width * 3) sum += rows[at] * w[k];
        out[c * width * height + y * width + x] = clip(sum) / 255;
      }
    }
  });
  return out;
}
