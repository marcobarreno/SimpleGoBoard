/**
 * Feature plane encoding (12-plane Go features + 6-plane raw) and
 * 8-fold dihedral symmetries matching gammago/engine/features.py.
 */

import {
  BLACK,
  BOARD_SIZE,
  EMPTY,
  NUM_ACTIONS,
  NUM_POINTS,
  PASS_MOVE,
  computeLibertyMap,
} from "./board.js";

export function encodeBoard(board, useGoPlanes = true) {
  const channels = useGoPlanes ? 12 : 6;
  const out = new Float32Array(channels * NUM_POINTS);

  const me = board.toPlay;
  const opp = -me;
  const grid = board.grid;

  const p0 = 0;
  const p1 = NUM_POINTS;
  const p2 = 2 * NUM_POINTS;
  const p3 = 3 * NUM_POINTS;
  const p4 = 4 * NUM_POINTS;
  const p5 = 5 * NUM_POINTS;

  for (let pt = 0; pt < NUM_POINTS; pt++) {
    const v = grid[pt];
    if (v === me) out[p0 + pt] = 1.0;
    else if (v === opp) out[p1 + pt] = 1.0;
    else out[p2 + pt] = 1.0;
  }

  if (board.lastMove >= 0 && board.lastMove < NUM_POINTS) {
    out[p3 + board.lastMove] = 1.0;
  }
  if (board.koPoint >= 0 && board.koPoint < NUM_POINTS) {
    out[p4 + board.koPoint] = 1.0;
  }
  if (board.toPlay === BLACK) {
    out.fill(1.0, p5, p5 + NUM_POINTS);
  }

  if (useGoPlanes) {
    const libs = computeLibertyMap(grid);
    const p6 = 6 * NUM_POINTS;
    const p7 = 7 * NUM_POINTS;
    const p8 = 8 * NUM_POINTS;
    const p9 = 9 * NUM_POINTS;
    const p10 = 10 * NUM_POINTS;
    const p11 = 11 * NUM_POINTS;

    for (let pt = 0; pt < NUM_POINTS; pt++) {
      const v = grid[pt];
      if (v === EMPTY) continue;
      const l = libs[pt];
      if (v === me) {
        if (l === 1) out[p6 + pt] = 1.0;
        else if (l === 2) out[p7 + pt] = 1.0;
        else if (l >= 3) out[p8 + pt] = 1.0;
      } else {
        if (l === 1) out[p9 + pt] = 1.0;
        else if (l === 2) out[p10 + pt] = 1.0;
        else if (l >= 3) out[p11 + pt] = 1.0;
      }
    }
  }

  return out;
}

/**
 * Compute source (old_r, old_c) for destination (r, c) under numpy:
 *   rot = symId & 3; flip = (symId & 4) != 0
 *   arr = np.rot90(planes, k=rot, axes=(-2, -1))
 *   if flip: arr = np.flip(arr, axis=-1)
 */
function _srcIndex(r, c, symId) {
  const N = BOARD_SIZE;
  const flip = (symId & 4) !== 0;
  const cAfterRot = flip ? N - 1 - c : c;
  const rot = symId & 3;
  let sr;
  let sc;
  if (rot === 0) {
    sr = r;
    sc = cAfterRot;
  } else if (rot === 1) {
    // rot90 CCW once: out[r, c] = in[c, N - 1 - r]
    sr = cAfterRot;
    sc = N - 1 - r;
  } else if (rot === 2) {
    sr = N - 1 - r;
    sc = N - 1 - cAfterRot;
  } else {
    // rot90 CCW 3x (= 90 CW): out[r, c] = in[N - 1 - c, r]
    sr = N - 1 - cAfterRot;
    sc = r;
  }
  return sr * N + sc;
}

// Precompute forward & inverse tables for all 8 dihedral symmetries
export const SYM_ACTION_FWD = Array.from({ length: 8 }, () => new Int32Array(NUM_ACTIONS));
export const SYM_ACTION_INV = Array.from({ length: 8 }, () => new Int32Array(NUM_ACTIONS));

for (let symId = 0; symId < 8; symId++) {
  const fwd = SYM_ACTION_FWD[symId];
  const inv = SYM_ACTION_INV[symId];
  for (let r = 0; r < BOARD_SIZE; r++) {
    for (let c = 0; c < BOARD_SIZE; c++) {
      const newIdx = r * BOARD_SIZE + c;
      const oldIdx = _srcIndex(r, c, symId);
      inv[newIdx] = oldIdx;
      fwd[oldIdx] = newIdx;
    }
  }
  fwd[PASS_MOVE] = PASS_MOVE;
  inv[PASS_MOVE] = PASS_MOVE;
}

/** Transform a (C, 9, 9) flat Float32Array under dihedral symmetry symId (0..7). */
export function applySymmetryPlanes(planes, channels, symId, outBuf = null) {
  const out = outBuf || new Float32Array(channels * NUM_POINTS);
  if (symId === 0) {
    out.set(planes);
    return out;
  }
  const inv = SYM_ACTION_INV[symId];
  for (let ch = 0; ch < channels; ch++) {
    const base = ch * NUM_POINTS;
    for (let newIdx = 0; newIdx < NUM_POINTS; newIdx++) {
      out[base + newIdx] = planes[base + inv[newIdx]];
    }
  }
  return out;
}
