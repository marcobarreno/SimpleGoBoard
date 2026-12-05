/**
 * 9x9 Go rules engine matching GammaGo (gammago/engine/board.py):
 * captures, suicide check, simple ko, simple eye detection,
 * Tromp-Taylor area scoring & ownership, GTP coordinates, and SGF export.
 */

export const BOARD_SIZE = 9;
export const NUM_POINTS = BOARD_SIZE * BOARD_SIZE; // 81
export const PASS_MOVE = NUM_POINTS; // 81
export const NUM_ACTIONS = NUM_POINTS + 1; // 82

export const EMPTY = 0;
export const BLACK = 1;
export const WHITE = -1;

export const GTP_COLUMNS = "ABCDEFGHJ"; // 'I' skipped in Go coordinates

// Precomputed orthogonal and diagonal neighbors for intersections 0..80
export const NEIGHBORS = Array.from({ length: NUM_POINTS }, (_, pt) => {
  const r = (pt / BOARD_SIZE) | 0;
  const c = pt % BOARD_SIZE;
  const out = [];
  if (r > 0) out.push((r - 1) * BOARD_SIZE + c);
  if (r < BOARD_SIZE - 1) out.push((r + 1) * BOARD_SIZE + c);
  if (c > 0) out.push(r * BOARD_SIZE + (c - 1));
  if (c < BOARD_SIZE - 1) out.push(r * BOARD_SIZE + (c + 1));
  return Int32Array.from(out);
});

export const DIAGONALS = Array.from({ length: NUM_POINTS }, (_, pt) => {
  const r = (pt / BOARD_SIZE) | 0;
  const c = pt % BOARD_SIZE;
  const out = [];
  if (r > 0 && c > 0) out.push((r - 1) * BOARD_SIZE + (c - 1));
  if (r > 0 && c < BOARD_SIZE - 1) out.push((r - 1) * BOARD_SIZE + (c + 1));
  if (r < BOARD_SIZE - 1 && c > 0) out.push((r + 1) * BOARD_SIZE + (c - 1));
  if (r < BOARD_SIZE - 1 && c < BOARD_SIZE - 1) out.push((r + 1) * BOARD_SIZE + (c + 1));
  return Int32Array.from(out);
});

export function moveToGtp(move) {
  if (move === PASS_MOVE) return "pass";
  if (move < 0 || move >= NUM_POINTS) return "-";
  const r = (move / BOARD_SIZE) | 0;
  const c = move % BOARD_SIZE;
  return `${GTP_COLUMNS[c]}${BOARD_SIZE - r}`;
}

export function gtpToMove(coord) {
  const s = String(coord).trim().toUpperCase();
  if (s === "PASS" || s === "") return PASS_MOVE;
  const col = GTP_COLUMNS.indexOf(s[0]);
  const rowNum = parseInt(s.slice(1), 10);
  if (col < 0 || Number.isNaN(rowNum) || rowNum < 1 || rowNum > BOARD_SIZE) {
    throw new Error(`Invalid GTP coordinate: ${coord}`);
  }
  const row = BOARD_SIZE - rowNum;
  return row * BOARD_SIZE + col;
}

// Reusable scratch buffers for fast group/liberty scans (single-threaded per worker)
const _visitedStamp = new Int32Array(NUM_POINTS);
const _libStamp = new Int32Array(NUM_POINTS);
const _stack = new Int32Array(NUM_POINTS);
let _stampCounter = 1;

function _nextStamp() {
  _stampCounter += 1;
  if (_stampCounter >= 0x7fffffff) {
    _visitedStamp.fill(0);
    _libStamp.fill(0);
    _stampCounter = 1;
  }
  return _stampCounter;
}

export function groupAndLiberties(grid, start) {
  const color = grid[start];
  const stamp = _nextStamp();
  let top = 0;
  _stack[top++] = start;
  _visitedStamp[start] = stamp;

  const stones = [start];
  let libertyCount = 0;
  let firstLiberty = -1;

  while (top > 0) {
    const pt = _stack[--top];
    const nbs = NEIGHBORS[pt];
    for (let i = 0; i < nbs.length; i++) {
      const nb = nbs[i];
      const val = grid[nb];
      if (val === EMPTY) {
        if (_libStamp[nb] !== stamp) {
          _libStamp[nb] = stamp;
          libertyCount += 1;
          if (firstLiberty < 0) firstLiberty = nb;
        }
      } else if (val === color && _visitedStamp[nb] !== stamp) {
        _visitedStamp[nb] = stamp;
        _stack[top++] = nb;
        stones.push(nb);
      }
    }
  }
  return { stones, libertyCount, firstLiberty };
}

export function computeLibertyMap(grid) {
  const libMap = new Int8Array(NUM_POINTS);
  const done = new Uint8Array(NUM_POINTS);
  for (let pt = 0; pt < NUM_POINTS; pt++) {
    const color = grid[pt];
    if (color === EMPTY || done[pt]) continue;
    const { stones, libertyCount } = groupAndLiberties(grid, pt);
    const cap = libertyCount < 3 ? libertyCount : 3;
    for (let i = 0; i < stones.length; i++) {
      const s = stones[i];
      done[s] = 1;
      libMap[s] = cap;
    }
  }
  return libMap;
}

export function isSimpleEye(grid, pt, color) {
  if (grid[pt] !== EMPTY) return false;
  const nbs = NEIGHBORS[pt];
  for (let i = 0; i < nbs.length; i++) {
    if (grid[nbs[i]] !== color) return false;
  }
  const diags = DIAGONALS[pt];
  let friendly = 0;
  for (let i = 0; i < diags.length; i++) {
    if (grid[diags[i]] === color) friendly += 1;
  }
  if (diags.length === 4) return friendly >= 3;
  return friendly === diags.length;
}

export class Board {
  constructor(opts = {}) {
    this.grid = opts.grid ? new Int8Array(opts.grid) : new Int8Array(NUM_POINTS);
    this.toPlay = opts.toPlay !== undefined ? opts.toPlay : BLACK;
    this.koPoint = opts.koPoint !== undefined ? opts.koPoint : -1;
    this.lastMove = opts.lastMove !== undefined ? opts.lastMove : -1;
    this.consecutivePasses = opts.consecutivePasses || 0;
    this.moveCount = opts.moveCount || 0;
    this.capturesBlack = opts.capturesBlack || 0;
    this.capturesWhite = opts.capturesWhite || 0;
    this.komi = opts.komi !== undefined ? opts.komi : 5.5;
    this.maxMoves = opts.maxMoves !== undefined ? opts.maxMoves : 180;
  }

  static empty(komi = 5.5, maxMoves = 180) {
    return new Board({ komi, maxMoves });
  }

  copy() {
    return new Board({
      grid: this.grid,
      toPlay: this.toPlay,
      koPoint: this.koPoint,
      lastMove: this.lastMove,
      consecutivePasses: this.consecutivePasses,
      moveCount: this.moveCount,
      capturesBlack: this.capturesBlack,
      capturesWhite: this.capturesWhite,
      komi: this.komi,
      maxMoves: this.maxMoves,
    });
  }

  isOver() {
    return this.consecutivePasses >= 2 || this.moveCount >= this.maxMoves;
  }

  isLegal(move) {
    if (move === PASS_MOVE) return true;
    if (move < 0 || move >= NUM_POINTS) return false;
    if (this.grid[move] !== EMPTY || move === this.koPoint) return false;

    const color = this.toPlay;
    const opp = -color;
    const nbs = NEIGHBORS[move];

    // Fast path: any empty neighbor guarantees legality
    for (let i = 0; i < nbs.length; i++) {
      if (this.grid[nbs[i]] === EMPTY) return true;
    }

    // Check if captures an adjacent opponent group or joins a friendly group with >1 liberty
    for (let i = 0; i < nbs.length; i++) {
      const nb = nbs[i];
      const val = this.grid[nb];
      if (val === opp) {
        const { libertyCount } = groupAndLiberties(this.grid, nb);
        if (libertyCount === 1) return true;
      } else if (val === color) {
        const { libertyCount } = groupAndLiberties(this.grid, nb);
        if (libertyCount > 1) return true;
      }
    }
    return false;
  }

  legalMoves(includePass = true, avoidSelfEyeFill = false) {
    const moves = [];
    for (let pt = 0; pt < NUM_POINTS; pt++) {
      if (this.grid[pt] !== EMPTY || pt === this.koPoint) continue;
      if (avoidSelfEyeFill && isSimpleEye(this.grid, pt, this.toPlay)) continue;
      if (this.isLegal(pt)) moves.push(pt);
    }
    if (includePass || moves.length === 0) {
      moves.push(PASS_MOVE);
    }
    return moves;
  }

  legalMask(includePass = true, avoidSelfEyeFill = false) {
    const mask = new Uint8Array(NUM_ACTIONS);
    let anyBoardMove = false;
    for (let pt = 0; pt < NUM_POINTS; pt++) {
      if (this.grid[pt] !== EMPTY || pt === this.koPoint) continue;
      if (avoidSelfEyeFill && isSimpleEye(this.grid, pt, this.toPlay)) continue;
      if (this.isLegal(pt)) {
        mask[pt] = 1;
        anyBoardMove = true;
      }
    }
    if (includePass || !anyBoardMove) {
      mask[PASS_MOVE] = 1;
    }
    return mask;
  }

  playInPlace(move) {
    if (move === PASS_MOVE) {
      this.toPlay = -this.toPlay;
      this.koPoint = -1;
      this.lastMove = PASS_MOVE;
      this.consecutivePasses += 1;
      this.moveCount += 1;
      return 0;
    }
    if (!this.isLegal(move)) {
      throw new Error(`Illegal move: ${move} (${moveToGtp(move)})`);
    }

    const color = this.toPlay;
    const opp = -color;
    this.grid[move] = color;

    let capturedTotal = 0;
    let singleCapturedPt = -1;
    const nbs = NEIGHBORS[move];
    for (let i = 0; i < nbs.length; i++) {
      const nb = nbs[i];
      if (this.grid[nb] === opp) {
        const { stones, libertyCount } = groupAndLiberties(this.grid, nb);
        if (libertyCount === 0) {
          for (let j = 0; j < stones.length; j++) {
            this.grid[stones[j]] = EMPTY;
          }
          capturedTotal += stones.length;
          if (capturedTotal === 1) singleCapturedPt = stones[0];
        }
      }
    }

    if (color === BLACK) this.capturesBlack += capturedTotal;
    else this.capturesWhite += capturedTotal;

    // Simple ko check
    let newKo = -1;
    if (capturedTotal === 1) {
      const { stones: ownStones, libertyCount: ownLibs } = groupAndLiberties(this.grid, move);
      if (ownStones.length === 1 && ownLibs === 1) {
        newKo = singleCapturedPt;
      }
    }

    this.koPoint = newKo;
    this.lastMove = move;
    this.consecutivePasses = 0;
    this.moveCount += 1;
    this.toPlay = opp;
    return capturedTotal;
  }

  play(move) {
    const nxt = this.copy();
    nxt.playInPlace(move);
    return nxt;
  }

  trompTaylorOwnership(deadMask = null) {
    const grid = this.grid;
    const own = new Float32Array(NUM_POINTS);
    const visited = new Uint8Array(NUM_POINTS);
    const region = [];
    const stack = [];

    const eff = (pt) => (deadMask && deadMask[pt] ? EMPTY : grid[pt]);

    for (let pt = 0; pt < NUM_POINTS; pt++) {
      const val = eff(pt);
      if (val === BLACK) {
        own[pt] = 1.0;
      } else if (val === WHITE) {
        own[pt] = -1.0;
      } else if (!visited[pt]) {
        visited[pt] = 1;
        region.length = 0;
        stack.length = 0;
        region.push(pt);
        stack.push(pt);
        let touchesBlack = false;
        let touchesWhite = false;

        while (stack.length > 0) {
          const cur = stack.pop();
          const nbs = NEIGHBORS[cur];
          for (let i = 0; i < nbs.length; i++) {
            const nb = nbs[i];
            const nval = eff(nb);
            if (nval === EMPTY) {
              if (!visited[nb]) {
                visited[nb] = 1;
                stack.push(nb);
                region.push(nb);
              }
            } else if (nval === BLACK) {
              touchesBlack = true;
            } else {
              touchesWhite = true;
            }
          }
        }

        if (touchesBlack && !touchesWhite) {
          for (let i = 0; i < region.length; i++) own[region[i]] = 1.0;
        } else if (touchesWhite && !touchesBlack) {
          for (let i = 0; i < region.length; i++) own[region[i]] = -1.0;
        }
      }
    }
    return own;
  }

  trompTaylorScore(deadMask = null) {
    const own = this.trompTaylorOwnership(deadMask);
    let blackArea = 0;
    let whiteArea = 0;
    for (let i = 0; i < NUM_POINTS; i++) {
      if (own[i] > 0.5) blackArea += 1;
      else if (own[i] < -0.5) whiteArea += 1;
    }
    return blackArea - whiteArea - this.komi;
  }

  areaBreakdown(deadMask = null) {
    const own = this.trompTaylorOwnership(deadMask);
    let blackStones = 0;
    let whiteStones = 0;
    let blackTerr = 0;
    let whiteTerr = 0;
    let deadBlack = 0;
    let deadWhite = 0;
    let dame = 0;
    for (let i = 0; i < NUM_POINTS; i++) {
      const g = this.grid[i];
      const isDead = Boolean(deadMask && deadMask[i]);
      if (isDead) {
        if (g === BLACK) deadBlack += 1;
        else if (g === WHITE) deadWhite += 1;
      }
      const eff = isDead ? EMPTY : g;
      if (eff === BLACK) blackStones += 1;
      else if (eff === WHITE) whiteStones += 1;
      else if (own[i] > 0.5) blackTerr += 1;
      else if (own[i] < -0.5) whiteTerr += 1;
      else dame += 1;
    }
    const blackArea = blackStones + blackTerr;
    const whiteArea = whiteStones + whiteTerr;
    const score = blackArea - whiteArea - this.komi;
    return {
      blackStones,
      whiteStones,
      blackTerr,
      whiteTerr,
      deadBlack,
      deadWhite,
      dame,
      blackArea,
      whiteArea,
      komi: this.komi,
      score,
      ownership: own,
    };
  }

  /** Detect dead connected groups using a neural ownership map (ownershipBlack[81] in [-1, +1]). */
  detectDeadFromOwnership(ownershipBlack, threshold = 0.35) {
    const dead = new Uint8Array(NUM_POINTS);
    if (!ownershipBlack) return dead;
    const visited = new Uint8Array(NUM_POINTS);
    for (let pt = 0; pt < NUM_POINTS; pt++) {
      const color = this.grid[pt];
      if (color === EMPTY || visited[pt]) continue;
      const { stones } = groupAndLiberties(this.grid, pt);
      let ownSum = 0.0;
      for (let i = 0; i < stones.length; i++) {
        visited[stones[i]] = 1;
        ownSum += ownershipBlack[stones[i]];
      }
      const avgOwn = ownSum / stones.length;
      // Black stone group owned strongly by White (avgOwn < -threshold), or vice versa
      if ((color === BLACK && avgOwn < -threshold) || (color === WHITE && avgOwn > threshold)) {
        for (let i = 0; i < stones.length; i++) dead[stones[i]] = 1;
      }
    }
    return dead;
  }

  winner() {
    const s = this.trompTaylorScore();
    if (s > 0) return BLACK;
    if (s < 0) return WHITE;
    return EMPTY;
  }

  outcomeFor(color) {
    const w = this.winner();
    if (w === EMPTY) return 0.0;
    return w === color ? 1.0 : -1.0;
  }
}

export function exportSgf(moves, meta = {}) {
  const letters = "abcdefghi";
  const komi = meta.komi !== undefined ? meta.komi : 5.5;
  const pb = (meta.blackName || "Black").replace(/\]/g, "");
  const pw = (meta.whiteName || "White").replace(/\]/g, "");
  const re = meta.result ? `RE[${meta.result.replace(/\]/g, "")}]` : "";
  const dt = new Date().toISOString().slice(0, 10);

  let sgf = `(;GM[1]FF[4]CA[UTF-8]AP[SimpleGoBoard:1.0]SZ[9]RU[Tromp-Taylor]KM[${komi}]DT[${dt}]PB[${pb}]PW[${pw}]${re}`;
  for (let i = 0; i < moves.length; i++) {
    const color = i % 2 === 0 ? "B" : "W";
    const mv = moves[i];
    if (mv === PASS_MOVE) {
      sgf += `;${color}[]`;
    } else {
      const r = (mv / BOARD_SIZE) | 0;
      const c = mv % BOARD_SIZE;
      sgf += `;${color}[${letters[c]}${letters[r]}]`;
    }
  }
  sgf += ")\n";
  return sgf;
}
