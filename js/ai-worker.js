/**
 * Dedicated Module Web Worker for GammaGo neural network & PUCT MCTS inference.
 * Keeps the 9x9 Go board UI responsive at 60fps during MCTS search and AI-vs-AI autoplay.
 */

import { Board } from "./board.js";
import { GammaGoNet } from "./nn.js";
import {
  analyzePosition,
  runMCTS,
  selectAlphaBetaMove,
  selectGreedyMove,
  selectPPOMove,
  selectRandomMove,
  selectTDMove,
} from "./agents.js";

const netCache = new Map();
const pendingLoads = new Map();

async function ensureModel(modelId, metaFile, weightsFile) {
  if (netCache.has(modelId)) return netCache.get(modelId);
  if (pendingLoads.has(modelId)) return pendingLoads.get(modelId);

  const p = (async () => {
    const metaUrl = new URL("../" + metaFile, import.meta.url);
    const binUrl = new URL("../" + weightsFile, import.meta.url);

    const [metaRes, binRes] = await Promise.all([fetch(metaUrl), fetch(binUrl)]);
    if (!metaRes.ok) throw new Error(`Failed to fetch ${metaFile} (${metaRes.status})`);
    if (!binRes.ok) throw new Error(`Failed to fetch ${weightsFile} (${binRes.status})`);

    const [meta, buf] = await Promise.all([metaRes.json(), binRes.arrayBuffer()]);
    const net = new GammaGoNet(meta, buf);
    netCache.set(modelId, net);
    pendingLoads.delete(modelId);
    return net;
  })();

  pendingLoads.set(modelId, p);
  return p;
}

function hydrateBoard(s) {
  return new Board({
    grid: s.grid,
    toPlay: s.toPlay,
    koPoint: s.koPoint,
    lastMove: s.lastMove,
    consecutivePasses: s.consecutivePasses,
    moveCount: s.moveCount,
    capturesBlack: s.capturesBlack,
    capturesWhite: s.capturesWhite,
    komi: s.komi,
    maxMoves: s.maxMoves,
  });
}

self.onmessage = async (event) => {
  const msg = event.data;
  try {
    if (msg.type === "load") {
      await ensureModel(msg.modelId, msg.metaFile, msg.weightsFile);
      self.postMessage({ type: "loaded", reqId: msg.reqId, modelId: msg.modelId });
      return;
    }

    if (msg.type === "move") {
      const board = hydrateBoard(msg.boardState);
      const cfg = msg.playerCfg;
      let result;

      if (cfg.kind === "random") {
        result = selectRandomMove(board);
      } else if (cfg.kind === "greedy") {
        result = selectGreedyMove(board);
      } else if (cfg.kind === "ab2") {
        result = selectAlphaBetaMove(board, 2, 20);
      } else if (cfg.kind === "nn") {
        const net = await ensureModel(cfg.modelId, cfg.metaFile, cfg.weightsFile);
        const evalSyms = cfg.evalSymmetries || 8;
        const temp = cfg.temperature || 0.0;

        if (!net.dualHead || net.algorithm === "td") {
          result = selectTDMove(net, board, {
            evalSymmetries: Math.min(evalSyms, 4),
            temperature: temp,
            avoidSelfEyeFill: true,
          });
        } else if (cfg.mctsSims && cfg.mctsSims > 0) {
          result = runMCTS(net, board, {
            numSimulations: cfg.mctsSims,
            evalSymmetries: evalSyms,
            temperature: temp,
            avoidSelfEyeFill: true,
            onProgress: (done, total) => {
              self.postMessage({ type: "progress", reqId: msg.reqId, done, total });
            },
          });
        } else {
          result = selectPPOMove(net, board, {
            evalSymmetries: evalSyms,
            temperature: temp,
            avoidSelfEyeFill: true,
          });
        }
      } else {
        throw new Error(`Unknown player kind: ${cfg.kind}`);
      }

      self.postMessage({ type: "moveResult", reqId: msg.reqId, result });
      return;
    }

    if (msg.type === "analyze") {
      const board = hydrateBoard(msg.boardState);
      const net = await ensureModel(msg.modelId, msg.metaFile, msg.weightsFile);
      const analysis = analyzePosition(net, board, msg.evalSymmetries || 4);
      self.postMessage({ type: "analysisResult", reqId: msg.reqId, modelId: msg.modelId, analysis });
    }
  } catch (err) {
    self.postMessage({
      type: "error",
      reqId: msg.reqId,
      message: err && err.message ? err.message : String(err),
    });
  }
};
