/**
 * High-DPI Canvas 9x9 Kaya-wood Go board renderer + synthesized Web Audio stone sound.
 * Supports:
 *   - Procedural kaya wood grain & beveled frame
 *   - Realistic slate (Black) and clamshell (White) 3D stones with soft shadows
 *   - Hover preview stone & illegal-move indicator
 *   - Last-move ring, simple ko marker, optional move numbers
 *   - Overlays: AI Policy / MCTS heatmap, KataGo Territory Ownership, Exact Tromp-Taylor Area
 */

import { BLACK, BOARD_SIZE, EMPTY, GTP_COLUMNS, PASS_MOVE, WHITE, groupAndLiberties } from "./board.js";

const STAR_POINTS = [
  [2, 2],
  [2, 6],
  [6, 2],
  [6, 6],
  [4, 4],
];

/** Subtle synthesized wooden-board stone placement click (no external audio files). */
export class StoneAudio {
  constructor() {
    this.enabled = true;
    this._ctx = null;
  }

  _ensureCtx() {
    if (!this._ctx && typeof window !== "undefined") {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (AudioCtx) this._ctx = new AudioCtx();
    }
    if (this._ctx && this._ctx.state === "suspended") {
      this._ctx.resume().catch(() => {});
    }
    return this._ctx;
  }

  playStone(captured = 0) {
    if (!this.enabled) return;
    const ctx = this._ensureCtx();
    if (!ctx) return;
    const now = ctx.currentTime;

    // Crisp transient click (stone hitting kaya wood)
    const bufferSize = Math.floor(ctx.sampleRate * 0.028);
    const noiseBuf = ctx.createBuffer(1, bufferSize, ctx.sampleRate);
    const data = noiseBuf.getChannelData(0);
    for (let i = 0; i < bufferSize; i++) {
      const env = Math.exp((-i / bufferSize) * 9.5);
      data[i] = (Math.random() * 2 - 1) * env;
    }
    const noise = ctx.createBufferSource();
    noise.buffer = noiseBuf;

    const filter = ctx.createBiquadFilter();
    filter.type = "bandpass";
    filter.frequency.setValueAtTime(1650 + Math.random() * 280, now);
    filter.Q.setValueAtTime(1.8, now);

    const nGain = ctx.createGain();
    nGain.gain.setValueAtTime(0.24, now);
    nGain.gain.exponentialRampToValueAtTime(0.001, now + 0.028);

    noise.connect(filter);
    filter.connect(nGain);
    nGain.connect(ctx.destination);
    noise.start(now);

    // Warm hollow wood body thump
    const osc = ctx.createOscillator();
    osc.type = "triangle";
    const baseFreq = 250 + Math.random() * 35;
    osc.frequency.setValueAtTime(baseFreq, now);
    osc.frequency.exponentialRampToValueAtTime(115, now + 0.055);

    const oGain = ctx.createGain();
    oGain.gain.setValueAtTime(0.18, now);
    oGain.gain.exponentialRampToValueAtTime(0.001, now + 0.06);

    osc.connect(oGain);
    oGain.connect(ctx.destination);
    osc.start(now);
    osc.stop(now + 0.065);

    // Subtle secondary clink if stones were captured
    if (captured > 0) {
      const cOsc = ctx.createOscillator();
      cOsc.type = "sine";
      cOsc.frequency.setValueAtTime(840, now + 0.055);
      cOsc.frequency.exponentialRampToValueAtTime(520, now + 0.12);
      const cGain = ctx.createGain();
      cGain.gain.setValueAtTime(0.06, now + 0.055);
      cGain.gain.exponentialRampToValueAtTime(0.001, now + 0.13);
      cOsc.connect(cGain);
      cGain.connect(ctx.destination);
      cOsc.start(now + 0.055);
      cOsc.stop(now + 0.135);
    }
  }

  playPass() {
    if (!this.enabled) return;
    const ctx = this._ensureCtx();
    if (!ctx) return;
    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    osc.type = "sine";
    osc.frequency.setValueAtTime(420, now);
    osc.frequency.exponentialRampToValueAtTime(340, now + 0.08);
    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0.06, now);
    gain.gain.exponentialRampToValueAtTime(0.001, now + 0.09);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(now);
    osc.stop(now + 0.095);
  }
}

export class BoardRenderer {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.dpr = Math.min(window.devicePixelRatio || 1, 2.5);
    this.size = 540;
    this.margin = 44;
    this.cell = (this.size - 2 * this.margin) / (BOARD_SIZE - 1);

    this._woodCanvas = null;
    this._woodSize = 0;
    this.hoverPt = -1;
  }

  resize(cssSize) {
    const clamped = Math.max(280, Math.min(680, Math.floor(cssSize)));
    this.dpr = Math.min(window.devicePixelRatio || 1, 2.5);
    this.size = clamped;
    this.margin = Math.round(clamped * 0.084);
    this.cell = (clamped - 2 * this.margin) / (BOARD_SIZE - 1);

    this.canvas.width = Math.round(clamped * this.dpr);
    this.canvas.height = Math.round(clamped * this.dpr);
    this.canvas.style.width = `${clamped}px`;
    this.canvas.style.height = `${clamped}px`;
    this._ensureWoodTexture();
  }

  _ensureWoodTexture() {
    const px = this.canvas.width;
    if (this._woodCanvas && this._woodSize === px) return;
    this._woodSize = px;

    const off = document.createElement("canvas");
    off.width = px;
    off.height = px;
    const g = off.getContext("2d");
    g.scale(this.dpr, this.dpr);

    const S = this.size;
    // Base kaya wood gradient (warm sunlit golden amber)
    const grad = g.createLinearGradient(0, 0, S, S);
    grad.addColorStop(0, "#E4B669");
    grad.addColorStop(0.5, "#DBA653");
    grad.addColorStop(1, "#CE9542");
    g.fillStyle = grad;
    g.fillRect(0, 0, S, S);

    // Subtle organic wood grain streaks
    g.save();
    let seed = 1337;
    const rand = () => {
      seed = (seed * 16807) % 2147483647;
      return (seed - 1) / 2147483646;
    };
    for (let i = 0; i < 95; i++) {
      const yBase = rand() * S;
      const amp = 1.5 + rand() * 4.5;
      const freq = 0.004 + rand() * 0.009;
      const phase = rand() * Math.PI * 2;
      g.beginPath();
      g.moveTo(0, yBase);
      for (let x = 0; x <= S; x += 24) {
        const y = yBase + Math.sin(x * freq + phase) * amp;
        g.lineTo(x, y);
      }
      g.strokeStyle =
        rand() > 0.45
          ? `rgba(130, 78, 22, ${0.025 + rand() * 0.04})`
          : `rgba(255, 232, 185, ${0.025 + rand() * 0.035})`;
      g.lineWidth = 0.7 + rand() * 2.1;
      g.stroke();
    }
    g.restore();

    // Inner subtle edge bevel for tactile depth
    g.strokeStyle = "rgba(255, 241, 210, 0.35)";
    g.lineWidth = 2;
    g.strokeRect(1, 1, S - 2, S - 2);
    g.strokeStyle = "rgba(92, 54, 16, 0.25)";
    g.lineWidth = 2;
    g.strokeRect(0, 0, S, S);

    this._woodCanvas = off;
  }

  pointToXY(pt) {
    const r = (pt / BOARD_SIZE) | 0;
    const c = pt % BOARD_SIZE;
    return {
      x: this.margin + c * this.cell,
      y: this.margin + r * this.cell,
    };
  }

  xyToPoint(clientX, clientY) {
    const rect = this.canvas.getBoundingClientRect();
    const x = clientX - rect.left;
    const y = clientY - rect.top;
    const c = Math.round((x - this.margin) / this.cell);
    const r = Math.round((y - this.margin) / this.cell);
    if (r < 0 || r >= BOARD_SIZE || c < 0 || c >= BOARD_SIZE) return -1;
    const gx = this.margin + c * this.cell;
    const gy = this.margin + r * this.cell;
    const dist = Math.hypot(x - gx, y - gy);
    if (dist > this.cell * 0.48) return -1;
    return r * BOARD_SIZE + c;
  }

  _drawStone(ctx, x, y, color, radius, alpha = 1.0) {
    ctx.save();
    ctx.globalAlpha = alpha;

    // Soft cast shadow on kaya wood
    if (alpha > 0.7) {
      ctx.beginPath();
      ctx.arc(x + radius * 0.11, y + radius * 0.14, radius * 1.01, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(42, 24, 6, 0.32)";
      ctx.fill();
    }

    if (color === BLACK) {
      // Nachiguro matte slate stone
      const grad = ctx.createRadialGradient(
        x - radius * 0.3,
        y - radius * 0.32,
        radius * 0.08,
        x,
        y,
        radius
      );
      grad.addColorStop(0, "#4B4E54");
      grad.addColorStop(0.35, "#232529");
      grad.addColorStop(1, "#0E0F12");
      ctx.beginPath();
      ctx.arc(x, y, radius, 0, Math.PI * 2);
      ctx.fillStyle = grad;
      ctx.fill();
      ctx.strokeStyle = "rgba(0, 0, 0, 0.55)";
      ctx.lineWidth = 0.8;
      ctx.stroke();
    } else {
      // Hamaguri warm clamshell stone
      const grad = ctx.createRadialGradient(
        x - radius * 0.28,
        y - radius * 0.32,
        radius * 0.06,
        x,
        y,
        radius
      );
      grad.addColorStop(0, "#FFFFFF");
      grad.addColorStop(0.62, "#F5F1E8");
      grad.addColorStop(0.92, "#DCD5C7");
      grad.addColorStop(1, "#C5BCAE");
      ctx.beginPath();
      ctx.arc(x, y, radius, 0, Math.PI * 2);
      ctx.fillStyle = grad;
      ctx.fill();
      ctx.strokeStyle = "rgba(95, 76, 52, 0.42)";
      ctx.lineWidth = 0.85;
      ctx.stroke();
    }
    ctx.restore();
  }

  render(state) {
    const {
      board,
      canHumanPlay = false,
      canMarkDead = false,
      deadMask = null,
      showMoveNumbers = false,
      moveNumberMap = null,
      overlayMode = "none", // "none" | "policy" | "ownership" | "area"
      policy = null,
      ownershipBlack = null,
      exactArea = null,
      hintMove = -1,
    } = state;

    const ctx = this.ctx;
    ctx.save();
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    if (this._woodCanvas) {
      ctx.drawImage(this._woodCanvas, 0, 0);
    }
    ctx.scale(this.dpr, this.dpr);

    const m = this.margin;
    const cell = this.cell;
    const span = cell * (BOARD_SIZE - 1);
    const stoneR = cell * 0.465;

    // 1. Grid lines
    ctx.strokeStyle = "#3D2B17";
    for (let i = 0; i < BOARD_SIZE; i++) {
      const pos = m + i * cell;
      const isEdge = i === 0 || i === BOARD_SIZE - 1;
      ctx.lineWidth = isEdge ? 1.5 : 1.0;

      ctx.beginPath();
      ctx.moveTo(m, pos);
      ctx.lineTo(m + span, pos);
      ctx.stroke();

      ctx.beginPath();
      ctx.moveTo(pos, m);
      ctx.lineTo(pos, m + span);
      ctx.stroke();
    }

    // 2. Star points (hoshi)
    ctx.fillStyle = "#322211";
    const starR = Math.max(2.6, cell * 0.078);
    for (const [sr, sc] of STAR_POINTS) {
      ctx.beginPath();
      ctx.arc(m + sc * cell, m + sr * cell, starR, 0, Math.PI * 2);
      ctx.fill();
    }

    // 3. Coordinate labels (A-J, 1-9)
    const coordFont = Math.max(10, Math.round(cell * 0.23));
    ctx.font = `600 ${coordFont}px "JetBrains Mono", ui-monospace, monospace`;
    ctx.fillStyle = "rgba(58, 38, 17, 0.72)";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    const labelOffset = Math.max(16, m * 0.54);
    for (let i = 0; i < BOARD_SIZE; i++) {
      const pos = m + i * cell;
      const colCh = GTP_COLUMNS[i];
      const rowStr = String(BOARD_SIZE - i);
      ctx.fillText(colCh, pos, m - labelOffset);
      ctx.fillText(colCh, pos, m + span + labelOffset);
      ctx.fillText(rowStr, m - labelOffset, pos);
      ctx.fillText(rowStr, m + span + labelOffset, pos);
    }

    // 4. Stones (dead stones rendered translucent with subtle vermilion X)
    for (let pt = 0; pt < BOARD_SIZE * BOARD_SIZE; pt++) {
      const val = board.grid[pt];
      if (val === EMPTY) continue;
      const isDead = Boolean(deadMask && deadMask[pt]);
      const { x, y } = this.pointToXY(pt);
      this._drawStone(ctx, x, y, val, stoneR, isDead ? 0.36 : 1.0);
      if (isDead) {
        const xs = stoneR * 0.36;
        ctx.save();
        ctx.strokeStyle = "rgba(191, 68, 53, 0.88)";
        ctx.lineWidth = 2.0;
        ctx.beginPath();
        ctx.moveTo(x - xs, y - xs);
        ctx.lineTo(x + xs, y + xs);
        ctx.moveTo(x + xs, y - xs);
        ctx.lineTo(x - xs, y + xs);
        ctx.stroke();
        ctx.restore();
      }
    }

    // 5. Simple Ko indicator
    if (board.koPoint >= 0 && board.koPoint < 81) {
      const { x, y } = this.pointToXY(board.koPoint);
      const ks = cell * 0.22;
      ctx.save();
      ctx.strokeStyle = "#B83B2E";
      ctx.lineWidth = 1.8;
      ctx.strokeRect(x - ks, y - ks, ks * 2, ks * 2);
      ctx.restore();
    }

    // 6. Optional Move Numbers OR Last Move ring
    if (showMoveNumbers && moveNumberMap) {
      const numFont = Math.max(10, Math.round(cell * 0.28));
      ctx.font = `600 ${numFont}px "JetBrains Mono", ui-monospace, monospace`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      for (let pt = 0; pt < 81; pt++) {
        const val = board.grid[pt];
        const num = moveNumberMap[pt];
        if (val === EMPTY || !num || (deadMask && deadMask[pt])) continue;
        const { x, y } = this.pointToXY(pt);
        const isLast = pt === board.lastMove;
        ctx.fillStyle = isLast
          ? val === BLACK
            ? "#F6B44E"
            : "#C04535"
          : val === BLACK
          ? "rgba(247, 243, 234, 0.9)"
          : "rgba(31, 29, 26, 0.88)";
        ctx.fillText(String(num), x, y + 0.5);
      }
    } else if (board.lastMove >= 0 && board.lastMove < 81) {
      const pt = board.lastMove;
      const val = board.grid[pt];
      if (val !== EMPTY && !(deadMask && deadMask[pt])) {
        const { x, y } = this.pointToXY(pt);
        ctx.save();
        ctx.beginPath();
        ctx.arc(x, y, stoneR * 0.36, 0, Math.PI * 2);
        ctx.strokeStyle = val === BLACK ? "#F4C26B" : "#C04535";
        ctx.lineWidth = 2.3;
        ctx.stroke();
        ctx.restore();
      }
    }

    // 7. Territory Ownership or Exact Tromp-Taylor Area Overlay
    if (overlayMode === "ownership" && ownershipBlack) {
      for (let pt = 0; pt < 81; pt++) {
        const v = ownershipBlack[pt];
        const mag = Math.abs(v);
        if (mag < 0.14) continue;
        const { x, y } = this.pointToXY(pt);
        const side = cell * (0.24 + 0.22 * mag);
        ctx.save();
        if (v > 0) {
          ctx.fillStyle = `rgba(22, 23, 26, ${0.18 + 0.52 * mag})`;
          ctx.strokeStyle = `rgba(255, 255, 255, ${0.35 * mag})`;
        } else {
          ctx.fillStyle = `rgba(255, 252, 245, ${0.25 + 0.6 * mag})`;
          ctx.strokeStyle = `rgba(31, 29, 26, ${0.38 * mag})`;
        }
        ctx.lineWidth = 1.0;
        ctx.fillRect(x - side / 2, y - side / 2, side, side);
        ctx.strokeRect(x - side / 2, y - side / 2, side, side);
        ctx.restore();
      }
    } else if (overlayMode === "area" && exactArea) {
      const own = exactArea.ownership;
      for (let pt = 0; pt < 81; pt++) {
        const isDead = Boolean(deadMask && deadMask[pt]);
        if (board.grid[pt] !== EMPTY && !isDead) continue;
        const v = own[pt];
        const { x, y } = this.pointToXY(pt);
        const side = cell * 0.28;
        ctx.save();
        if (v > 0.5) {
          ctx.fillStyle = "rgba(20, 21, 24, 0.85)";
          ctx.fillRect(x - side / 2, y - side / 2, side, side);
        } else if (v < -0.5) {
          ctx.fillStyle = "rgba(252, 249, 242, 0.92)";
          ctx.strokeStyle = "rgba(31, 29, 26, 0.55)";
          ctx.lineWidth = 1.1;
          ctx.fillRect(x - side / 2, y - side / 2, side, side);
          ctx.strokeRect(x - side / 2, y - side / 2, side, side);
        } else {
          // Neutral dame
          ctx.beginPath();
          ctx.arc(x, y, cell * 0.08, 0, Math.PI * 2);
          ctx.fillStyle = "rgba(120, 102, 82, 0.48)";
          ctx.fill();
        }
        ctx.restore();
      }
    }

    // 8. Policy / MCTS Candidate Move Heatmap Overlay
    if (overlayMode === "policy" && policy) {
      let maxP = 0;
      let bestPt = -1;
      for (let pt = 0; pt < 81; pt++) {
        if (board.grid[pt] === EMPTY && policy[pt] > maxP) {
          maxP = policy[pt];
          bestPt = pt;
        }
      }
      const pFont = Math.max(9, Math.round(cell * 0.22));
      ctx.font = `700 ${pFont}px "JetBrains Mono", ui-monospace, monospace`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";

      for (let pt = 0; pt < 81; pt++) {
        if (board.grid[pt] !== EMPTY) continue;
        const p = policy[pt];
        if (p < 0.025) continue;
        const rel = maxP > 0 ? p / maxP : 0;
        const { x, y } = this.pointToXY(pt);
        const r = stoneR * (0.48 + 0.42 * Math.sqrt(rel));
        const isBest = pt === bestPt;

        ctx.save();
        ctx.beginPath();
        ctx.arc(x, y, r, 0, Math.PI * 2);
        ctx.fillStyle = isBest
          ? "rgba(40, 102, 85, 0.92)"
          : `rgba(40, 102, 85, ${0.42 + 0.42 * rel})`;
        ctx.fill();
        ctx.strokeStyle = isBest ? "#FDFBF7" : "rgba(253, 251, 247, 0.72)";
        ctx.lineWidth = isBest ? 2.0 : 1.1;
        ctx.stroke();

        if (p >= 0.05 || isBest) {
          ctx.fillStyle = "#FDFBF7";
          ctx.fillText(`${Math.round(p * 100)}`, x, y + 0.5);
        }
        ctx.restore();
      }
    }

    // 9. One-shot Hint ring (when user clicks Hint button)
    if (hintMove >= 0 && hintMove < 81 && board.grid[hintMove] === EMPTY) {
      const { x, y } = this.pointToXY(hintMove);
      ctx.save();
      ctx.beginPath();
      ctx.arc(x, y, stoneR * 0.85, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(44, 107, 89, 0.24)";
      ctx.fill();
      ctx.strokeStyle = "#2C6B59";
      ctx.lineWidth = 2.6;
      ctx.setLineDash([5, 3]);
      ctx.stroke();
      ctx.restore();
    }

    // 10. Interactive hover feedback: either dead-stone group highlight OR stone placement ghost
    if (canMarkDead && this.hoverPt >= 0 && this.hoverPt < 81 && board.grid[this.hoverPt] !== EMPTY) {
      const { stones } = groupAndLiberties(board.grid, this.hoverPt);
      ctx.save();
      ctx.strokeStyle = "#BF4435";
      ctx.lineWidth = 2.2;
      ctx.setLineDash([4, 3]);
      for (let i = 0; i < stones.length; i++) {
        const { x, y } = this.pointToXY(stones[i]);
        ctx.beginPath();
        ctx.arc(x, y, stoneR * 1.04, 0, Math.PI * 2);
        ctx.stroke();
      }
      ctx.restore();
    } else if (
      canHumanPlay &&
      this.hoverPt >= 0 &&
      this.hoverPt < 81 &&
      board.grid[this.hoverPt] === EMPTY
    ) {
      const { x, y } = this.pointToXY(this.hoverPt);
      if (board.isLegal(this.hoverPt)) {
        this._drawStone(ctx, x, y, board.toPlay, stoneR * 0.96, 0.42);
      } else {
        // Subtle illegal/ko cross
        const s = cell * 0.16;
        ctx.save();
        ctx.strokeStyle = "rgba(192, 69, 53, 0.78)";
        ctx.lineWidth = 2.2;
        ctx.beginPath();
        ctx.moveTo(x - s, y - s);
        ctx.lineTo(x + s, y + s);
        ctx.moveTo(x + s, y - s);
        ctx.lineTo(x - s, y + s);
        ctx.stroke();
        ctx.restore();
      }
    }

    ctx.restore();
  }
}

export { PASS_MOVE };
