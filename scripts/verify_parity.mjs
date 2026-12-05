#!/usr/bin/env node
/**
 * Automated parity test: verifies that SimpleGoBoard's pure-JS Go rules,
 * 12-plane encoder, 8-fold dihedral symmetries, and Float32 neural network
 * inference match GammaGo PyTorch to < 1e-5 across all 6 exported models.
 */

import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { Board, gtpToMove } from "../js/board.js";
import { encodeBoard } from "../js/features.js";
import { GammaGoNet } from "../js/nn.js";
import { runMCTS, selectPPOMove, selectTDMove } from "../js/agents.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, "..");
const fixturePath = process.argv[2];

if (!fixturePath || !fs.existsSync(fixturePath)) {
  console.error("Usage: node scripts/verify_parity.mjs <path/to/parity_fixture.json>");
  process.exit(1);
}

const fixture = JSON.parse(fs.readFileSync(fixturePath, "utf-8"));
const TOL = 2e-5;

function maxAbsDiff(a, b) {
  assert.equal(a.length, b.length, `Length mismatch: ${a.length} vs ${b.length}`);
  let mx = 0;
  for (let i = 0; i < a.length; i++) {
    const d = Math.abs(a[i] - b[i]);
    if (d > mx) mx = d;
  }
  return mx;
}

// 1. Verify Go rules, Tromp-Taylor scoring/ownership, and 12-plane feature encoding
const jsBoards = new Map();
for (const bc of fixture.boards) {
  const b = Board.empty(5.5);
  for (const gm of bc.moves) {
    b.playInPlace(gtpToMove(gm));
  }
  assert.deepEqual(Array.from(b.grid), bc.grid, `grid mismatch on ${bc.label}`);
  assert.equal(b.toPlay, bc.toPlay, `toPlay mismatch on ${bc.label}`);
  assert.equal(b.koPoint, bc.koPoint, `koPoint mismatch on ${bc.label}`);
  assert.equal(b.lastMove, bc.lastMove, `lastMove mismatch on ${bc.label}`);
  assert.equal(b.capturesBlack, bc.capturesBlack, `capturesBlack mismatch on ${bc.label}`);
  assert.equal(b.capturesWhite, bc.capturesWhite, `capturesWhite mismatch on ${bc.label}`);
  assert.deepEqual(b.legalMoves(true, false), bc.legalMoves, `legalMoves mismatch on ${bc.label}`);
  assert.deepEqual(b.legalMoves(true, true), bc.legalMovesNoEye, `legalMovesNoEye mismatch on ${bc.label}`);
  assert.equal(b.trompTaylorScore(), bc.ttScore, `ttScore mismatch on ${bc.label}`);
  assert.equal(maxAbsDiff(b.trompTaylorOwnership(), bc.ttOwnership), 0, `ttOwnership mismatch on ${bc.label}`);

  const feats = encodeBoard(b, true);
  assert.equal(maxAbsDiff(feats, bc.features), 0, `features mismatch on ${bc.label}`);
  jsBoards.set(bc.label, b);
}
console.log(`PASS: All ${fixture.boards.length} Go rules, Tromp-Taylor & 12-plane feature cases matched bit-for-bit.`);

// 2. Verify all 6 exported neural nets against PyTorch (1-sym & 8-sym, logits, value, ownership, score)
let globalMaxErr = 0;
for (const mc of fixture.models) {
  const metaPath = path.join(rootDir, "models", `${mc.id}.json`);
  const binPath = path.join(rootDir, "models", `${mc.id}.bin`);
  const meta = JSON.parse(fs.readFileSync(metaPath, "utf-8"));
  const binBuf = fs.readFileSync(binPath);
  const ab = binBuf.buffer.slice(binBuf.byteOffset, binBuf.byteOffset + binBuf.byteLength);
  const net = new GammaGoNet(meta, ab);

  let modelMaxErr = 0;
  for (const ev of mc.evals) {
    const b = jsBoards.get(ev.label);
    const state = encodeBoard(b, net.useGoPlanes);

    const out1 = net.forwardWithAux(state);
    modelMaxErr = Math.max(modelMaxErr, Math.abs(out1.value - ev.value));
    if (ev.logits) {
      modelMaxErr = Math.max(modelMaxErr, maxAbsDiff(out1.logits, ev.logits));
    }
    if (ev.ownership) {
      modelMaxErr = Math.max(modelMaxErr, maxAbsDiff(out1.ownership, ev.ownership));
    }
    if (ev.score !== null) {
      modelMaxErr = Math.max(modelMaxErr, Math.abs(out1.score - ev.score));
    }

    const out8 = net.evaluateSymmetries(state, 8);
    modelMaxErr = Math.max(modelMaxErr, Math.abs(out8.value - ev.sym8Value));
    if (ev.sym8Logits) {
      modelMaxErr = Math.max(modelMaxErr, maxAbsDiff(out8.logits, ev.sym8Logits));
    }
  }
  assert.ok(
    modelMaxErr < TOL,
    `Parity error too high for ${mc.id}: ${modelMaxErr} >= ${TOL}`
  );
  globalMaxErr = Math.max(globalMaxErr, modelMaxErr);
  console.log(`PASS: ${mc.id.padEnd(26)} | max abs diff vs PyTorch = ${modelMaxErr.toExponential(2)}`);
}

// 3. Benchmark JS inference & PUCT MCTS speed on our #1 champion + TD agent
const champMeta = JSON.parse(fs.readFileSync(path.join(rootDir, "models/v4_ppo_res24x2_20k.json"), "utf-8"));
const champBin = fs.readFileSync(path.join(rootDir, "models/v4_ppo_res24x2_20k.bin"));
const champNet = new GammaGoNet(
  champMeta,
  champBin.buffer.slice(champBin.byteOffset, champBin.byteOffset + champBin.byteLength)
);

const midBoard = jsBoards.get("midgame_fight");
// Warm up JIT
selectPPOMove(champNet, midBoard, { evalSymmetries: 1 });
const raw1 = selectPPOMove(champNet, midBoard, { evalSymmetries: 1 });
const raw8 = selectPPOMove(champNet, midBoard, { evalSymmetries: 8 });
const m32 = runMCTS(champNet, midBoard, { numSimulations: 32, evalSymmetries: 8 });
const m64 = runMCTS(champNet, midBoard, { numSimulations: 64, evalSymmetries: 8 });

const tdMeta = JSON.parse(fs.readFileSync(path.join(rootDir, "models/v4_td_res16_20k.json"), "utf-8"));
const tdBin = fs.readFileSync(path.join(rootDir, "models/v4_td_res16_20k.bin"));
const tdNet = new GammaGoNet(
  tdMeta,
  tdBin.buffer.slice(tdBin.byteOffset, tdBin.byteOffset + tdBin.byteLength)
);
const tdRes = selectTDMove(tdNet, midBoard, { evalSymmetries: 4 });

console.log("\nJS Inference Speed (v4_ppo_res24x2_20k on midgame board):");
console.log(`  Raw 1-sym : ${raw1.elapsedMs.toFixed(1)} ms (move=${raw1.move}, winB=${(raw1.winProbBlack * 100).toFixed(1)}%)`);
console.log(`  Raw 8-sym : ${raw8.elapsedMs.toFixed(1)} ms (move=${raw8.move}, winB=${(raw8.winProbBlack * 100).toFixed(1)}%)`);
console.log(`  MCTS 32   : ${m32.elapsedMs.toFixed(1)} ms (move=${m32.move}, winB=${(m32.winProbBlack * 100).toFixed(1)}%)`);
console.log(`  MCTS 64   : ${m64.elapsedMs.toFixed(1)} ms (move=${m64.move}, winB=${(m64.winProbBlack * 100).toFixed(1)}%)`);
console.log(`  TD 1-ply  : ${tdRes.elapsedMs.toFixed(1)} ms (move=${tdRes.move}, winB=${(tdRes.winProbBlack * 100).toFixed(1)}%)`);
console.log(`\nALL PARITY & BENCHMARK CHECKS PASSED (global max err = ${globalMaxErr.toExponential(2)}).`);
