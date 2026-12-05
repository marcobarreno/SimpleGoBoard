/**
 * Go AI agents running in browser or Web Worker:
 *   - PPO raw policy+value agent (with 1..8 dihedral symmetry averaging)
 *   - PUCT MCTS agent (KataGo FPU reduction, exact match to gammago/agents/mcts_agent.py)
 *   - TD(lambda) 1-ply afterstate value agent
 *   - Classic heuristic baselines: 2-ply Alpha-Beta, Greedy Capture, Random
 */

import {
  BLACK,
  EMPTY,
  NEIGHBORS,
  NUM_ACTIONS,
  NUM_POINTS,
  PASS_MOVE,
  computeLibertyMap,
  groupAndLiberties,
  isSimpleEye,
} from "./board.js";
import { SYM_ACTION_FWD, applySymmetryPlanes, encodeBoard } from "./features.js";

function maskedSoftmax(logits, mask, temperature = 1.0) {
  const probs = new Float64Array(NUM_ACTIONS);
  const t = Math.max(1e-6, temperature);
  let maxVal = -Infinity;
  for (let a = 0; a < NUM_ACTIONS; a++) {
    if (mask[a]) {
      const v = logits[a] / t;
      if (v > maxVal) maxVal = v;
    }
  }
  let sum = 0.0;
  for (let a = 0; a < NUM_ACTIONS; a++) {
    if (mask[a]) {
      const diff = logits[a] / t - maxVal;
      const e = Math.exp(diff < -40.0 ? -40.0 : diff);
      probs[a] = e;
      sum += e;
    }
  }
  if (sum > 0) {
    for (let a = 0; a < NUM_ACTIONS; a++) probs[a] /= sum;
  } else {
    let cnt = 0;
    for (let a = 0; a < NUM_ACTIONS; a++) if (mask[a]) cnt++;
    const u = 1.0 / Math.max(1, cnt);
    for (let a = 0; a < NUM_ACTIONS; a++) if (mask[a]) probs[a] = u;
  }
  return probs;
}

function sampleFromProbs(probs) {
  const r = Math.random();
  let cum = 0.0;
  let last = PASS_MOVE;
  for (let a = 0; a < NUM_ACTIONS; a++) {
    if (probs[a] > 0) {
      last = a;
      cum += probs[a];
      if (r <= cum) return a;
    }
  }
  return last;
}

function topMovesFromDist(dist, limit = 6) {
  const items = [];
  for (let a = 0; a < NUM_ACTIONS; a++) {
    if (dist[a] > 0.005) items.push({ move: a, prob: dist[a] });
  }
  items.sort((x, y) => y.prob - x.prob);
  return items.slice(0, limit);
}

function decodeScoreBlack(rawScore, sign) {
  if (rawScore === null || rawScore === undefined) return null;
  const clamped = Math.max(-0.96, Math.min(0.96, rawScore));
  return Math.atanh(clamped) * 20.0 * sign;
}

/**
 * Evaluate board state for UI analysis (policy probabilities, win value from Black's perspective,
 * ownership map from Black's perspective, and predicted score margin from Black's perspective).
 */
export function analyzePosition(net, board, evalSymmetries = 4) {
  const state = encodeBoard(board, net.useGoPlanes);
  const mask = board.legalMask(true, true);
  const res = net.evaluateSymmetries(state, evalSymmetries);

  const policy = res.logits ? maskedSoftmax(res.logits, mask, 1.0) : null;
  const sign = board.toPlay === BLACK ? 1.0 : -1.0;
  const valueBlack = res.value * sign;
  const ownershipBlack = res.ownership
    ? Float32Array.from(res.ownership, (v) => v * sign)
    : null;
  const scoreEstBlack = decodeScoreBlack(res.score, sign);

  return {
    valueToPlay: res.value,
    valueBlack,
    winProbBlack: 0.5 * (valueBlack + 1.0),
    policy: policy ? Float32Array.from(policy) : null,
    ownershipBlack,
    scoreEstBlack,
    topCandidates: policy ? topMovesFromDist(policy, 5) : [],
  };
}

/** Select a move from a dual-head PPO network (0-ply raw policy). */
export function selectPPOMove(net, board, opts = {}) {
  const t0 = performance.now();
  const evalSyms = opts.evalSymmetries || 8;
  const temperature = opts.temperature || 0.0;
  const avoidEye = opts.avoidSelfEyeFill !== false;

  const state = encodeBoard(board, net.useGoPlanes);
  const mask = board.legalMask(true, avoidEye);
  const res = net.evaluateSymmetries(state, evalSyms);
  const probs = maskedSoftmax(res.logits, mask, temperature > 1e-4 ? temperature : 1.0);

  let chosen = PASS_MOVE;
  if (temperature > 1e-4) {
    chosen = sampleFromProbs(probs);
  } else {
    let bestP = -1;
    for (let a = 0; a < NUM_ACTIONS; a++) {
      if (mask[a] && probs[a] > bestP) {
        bestP = probs[a];
        chosen = a;
      }
    }
  }

  const sign = board.toPlay === BLACK ? 1.0 : -1.0;
  return {
    move: chosen,
    valueToPlay: res.value,
    valueBlack: res.value * sign,
    winProbBlack: 0.5 * (res.value * sign + 1.0),
    policy: Float32Array.from(probs),
    ownershipBlack: res.ownership ? Float32Array.from(res.ownership, (v) => v * sign) : null,
    scoreEstBlack: decodeScoreBlack(res.score, sign),
    topCandidates: topMovesFromDist(probs, 5),
    sims: 0,
    elapsedMs: performance.now() - t0,
  };
}

/** PUCT Monte Carlo Tree Search wrapping any dual-head GammaGo network. */
export function runMCTS(net, board, opts = {}) {
  const t0 = performance.now();
  const sims = Math.max(1, opts.numSimulations || 32);
  const cPuct = opts.cPuct !== undefined ? opts.cPuct : 1.5;
  const fpuReduction = opts.fpuReduction !== undefined ? opts.fpuReduction : 0.2;
  const evalSyms = opts.evalSymmetries || 8;
  const temperature = opts.temperature || 0.0;
  const avoidEye = opts.avoidSelfEyeFill !== false;
  const onProgress = opts.onProgress || null;

  function makeNode(prior) {
    return {
      prior,
      visits: 0,
      valueSum: 0.0,
      nnValue: 0.0,
      children: null,
      actions: null,
      expanded: false,
    };
  }

  let rootOwn = null;
  let rootScore = null;

  function expand(node, b, isRoot) {
    const state = encodeBoard(b, net.useGoPlanes);
    const mask = b.legalMask(true, avoidEye);
    let res;
    if (isRoot) {
      res = net.evaluateSymmetries(state, evalSyms);
      rootOwn = res.ownership;
      rootScore = res.score;
    } else {
      const sid = (Math.random() * 8) | 0;
      const symState =
        sid === 0 ? state : applySymmetryPlanes(state, net.inChannels, sid, net._symScratch);
      const raw = net.forwardWithAux(symState);
      if (sid === 0) {
        res = raw;
      } else {
        const fwd = SYM_ACTION_FWD[sid];
        const unrot = new Float32Array(NUM_ACTIONS);
        for (let a = 0; a < NUM_ACTIONS; a++) unrot[a] = raw.logits[fwd[a]];
        res = { logits: unrot, value: raw.value, ownership: null, score: null };
      }
    }

    const priors = maskedSoftmax(res.logits, mask, 1.0);
    const actions = [];
    const children = [];
    for (let a = 0; a < NUM_ACTIONS; a++) {
      if (mask[a]) {
        actions.push(a);
        children.push(makeNode(priors[a]));
      }
    }
    if (actions.length === 0) {
      actions.push(PASS_MOVE);
      children.push(makeNode(1.0));
    }

    node.actions = actions;
    node.children = children;
    node.nnValue = res.value;
    node.expanded = true;
    return res.value;
  }

  function selectChild(node) {
    const sqrtN = Math.sqrt(Math.max(1, node.visits));
    const children = node.children;
    let visitedPriorSum = 0.0;
    for (let i = 0; i < children.length; i++) {
      if (children[i].visits > 0) visitedPriorSum += children[i].prior;
    }
    const fpuVal = node.nnValue - fpuReduction * Math.sqrt(Math.max(0.0, visitedPriorSum));

    let bestScore = -1e18;
    let bestIdx = 0;
    for (let i = 0; i < children.length; i++) {
      const c = children[i];
      const q = c.visits > 0 ? c.valueSum / c.visits : fpuVal;
      const u = (cPuct * c.prior * sqrtN) / (1.0 + c.visits);
      const s = q + u;
      if (s > bestScore) {
        bestScore = s;
        bestIdx = i;
      }
    }
    return bestIdx;
  }

  const root = makeNode(1.0);
  const rootNnVal = expand(root, board, true);
  root.visits = 1;
  root.valueSum = -rootNnVal;

  const progressStep = Math.max(8, (sims / 4) | 0);
  for (let s = 0; s < sims; s++) {
    const simBoard = board.copy();
    let node = root;
    const path = [root];

    while (node.expanded && node.children.length > 0 && !simBoard.isOver()) {
      const idx = selectChild(node);
      const act = node.actions[idx];
      node = node.children[idx];
      simBoard.playInPlace(act);
      path.push(node);
    }

    let leafVal;
    if (simBoard.isOver()) {
      leafVal = simBoard.outcomeFor(simBoard.toPlay);
    } else {
      leafVal = expand(node, simBoard, false);
    }

    let val = -leafVal;
    for (let i = path.length - 1; i >= 0; i--) {
      path[i].visits += 1;
      path[i].valueSum += val;
      val = -val;
    }

    if (onProgress && (s + 1) % progressStep === 0) {
      onProgress(s + 1, sims);
    }
  }

  const visitPolicy = new Float32Array(NUM_ACTIONS);
  let totalV = 0;
  for (let i = 0; i < root.actions.length; i++) {
    totalV += root.children[i].visits;
  }
  for (let i = 0; i < root.actions.length; i++) {
    visitPolicy[root.actions[i]] =
      totalV > 0 ? root.children[i].visits / totalV : root.children[i].prior;
  }

  // Pick move by max visits (tie-break by Q) or temperature-sampled
  let chosen = PASS_MOVE;
  if (temperature > 1e-3 && totalV > 0) {
    const powered = new Float64Array(NUM_ACTIONS);
    let pSum = 0;
    for (let i = 0; i < root.actions.length; i++) {
      const v = root.children[i].visits;
      if (v > 0) {
        const pv = Math.pow(v, 1.0 / temperature);
        powered[root.actions[i]] = pv;
        pSum += pv;
      }
    }
    if (pSum > 0) {
      for (let a = 0; a < NUM_ACTIONS; a++) powered[a] /= pSum;
      chosen = sampleFromProbs(powered);
    }
  } else {
    let bestV = -1;
    let bestQ = -1e18;
    for (let i = 0; i < root.actions.length; i++) {
      const c = root.children[i];
      const q = c.visits > 0 ? c.valueSum / c.visits : -1e18;
      if (c.visits > bestV || (c.visits === bestV && q > bestQ)) {
        bestV = c.visits;
        bestQ = q;
        chosen = root.actions[i];
      }
    }
  }

  // Root Q from current player's perspective
  const rootValToPlay = -root.valueSum / root.visits;
  const sign = board.toPlay === BLACK ? 1.0 : -1.0;

  const topCandidates = root.actions
    .map((act, i) => ({
      move: act,
      prob: visitPolicy[act],
      visits: root.children[i].visits,
      q: root.children[i].visits > 0 ? root.children[i].valueSum / root.children[i].visits : 0,
    }))
    .filter((x) => x.visits > 0)
    .sort((a, b) => b.visits - a.visits || b.q - a.q)
    .slice(0, 5);

  return {
    move: chosen,
    valueToPlay: rootValToPlay,
    valueBlack: rootValToPlay * sign,
    winProbBlack: 0.5 * (rootValToPlay * sign + 1.0),
    policy: visitPolicy,
    ownershipBlack: rootOwn ? Float32Array.from(rootOwn, (v) => v * sign) : null,
    scoreEstBlack: decodeScoreBlack(rootScore, sign),
    topCandidates,
    sims,
    elapsedMs: performance.now() - t0,
  };
}

/** TD(lambda) 1-ply afterstate value agent. */
export function selectTDMove(net, board, opts = {}) {
  const t0 = performance.now();
  const evalSyms = opts.evalSymmetries || 4;
  const temperature = opts.temperature || 0.0;
  const avoidEye = opts.avoidSelfEyeFill !== false;

  // Root evaluation for ownership overlay
  const rootState = encodeBoard(board, net.useGoPlanes);
  const rootRes = net.evaluateSymmetries(rootState, Math.min(4, evalSyms));

  const moves = board.legalMoves(true, avoidEye);
  const qVals = new Float64Array(moves.length);
  for (let i = 0; i < moves.length; i++) {
    const nxt = board.play(moves[i]);
    const st = encodeBoard(nxt, net.useGoPlanes);
    const ev = net.evaluateSymmetries(st, evalSyms);
    qVals[i] = -ev.value; // afterstate has opponent to play
  }

  // Build soft distribution for heatmap visualization
  const policy = new Float32Array(NUM_ACTIONS);
  let maxQ = -Infinity;
  for (let i = 0; i < moves.length; i++) if (qVals[i] > maxQ) maxQ = qVals[i];

  const dispTemp = temperature > 1e-4 ? temperature : 0.08;
  let sumE = 0.0;
  for (let i = 0; i < moves.length; i++) {
    const e = Math.exp(Math.max(-40, (qVals[i] - maxQ) / dispTemp));
    policy[moves[i]] = e;
    sumE += e;
  }
  if (sumE > 0) {
    for (let i = 0; i < moves.length; i++) policy[moves[i]] /= sumE;
  }

  let chosenIdx = 0;
  if (temperature > 1e-4) {
    const chosenMove = sampleFromProbs(policy);
    chosenIdx = Math.max(0, moves.indexOf(chosenMove));
  } else {
    const best = [];
    for (let i = 0; i < moves.length; i++) {
      if (qVals[i] >= maxQ - 1e-7) best.push(i);
    }
    chosenIdx = best[(Math.random() * best.length) | 0];
  }

  const chosen = moves[chosenIdx];
  const valToPlay = qVals[chosenIdx];
  const sign = board.toPlay === BLACK ? 1.0 : -1.0;

  return {
    move: chosen,
    valueToPlay: valToPlay,
    valueBlack: valToPlay * sign,
    winProbBlack: 0.5 * (valToPlay * sign + 1.0),
    policy,
    ownershipBlack: rootRes.ownership ? Float32Array.from(rootRes.ownership, (v) => v * sign) : null,
    scoreEstBlack: decodeScoreBlack(rootRes.score, sign),
    topCandidates: topMovesFromDist(policy, 5),
    sims: 0,
    elapsedMs: performance.now() - t0,
  };
}

/** Heuristic evaluation for the built-in 2-ply Alpha-Beta baseline (matches gammago/agents/alphabeta.py). */
function evaluateHeuristic(board, color) {
  const grid = board.grid;
  const opp = -color;
  const libs = computeLibertyMap(grid);

  let stoneDiff = 0;
  let myAtari = 0;
  let oppAtari = 0;
  let myLow = 0;
  let oppLow = 0;
  let myStrong = 0;
  let oppStrong = 0;
  let territory = 0;
  let influence = 0;

  for (let pt = 0; pt < NUM_POINTS; pt++) {
    const g = grid[pt];
    if (g === color) {
      stoneDiff += 1;
      if (libs[pt] === 1) myAtari += 1;
      else if (libs[pt] === 2) myLow += 1;
      else myStrong += 1;
    } else if (g === opp) {
      stoneDiff -= 1;
      if (libs[pt] === 1) oppAtari += 1;
      else if (libs[pt] === 2) oppLow += 1;
      else oppStrong += 1;
    } else {
      const nbs = NEIGHBORS[pt];
      let mc = 0;
      let oc = 0;
      for (let i = 0; i < nbs.length; i++) {
        if (grid[nbs[i]] === color) mc++;
        else if (grid[nbs[i]] === opp) oc++;
      }
      if (mc === nbs.length) territory += 1;
      else if (oc === nbs.length) territory -= 1;
      else if (mc > oc) influence += 0.35;
      else if (oc > mc) influence -= 0.35;
    }
  }

  const komiAdj = color === BLACK ? -board.komi : board.komi;
  return (
    1.5 * stoneDiff +
    1.1 * territory +
    0.7 * influence +
    0.35 * (myStrong - oppStrong) +
    0.15 * (myLow - oppLow) -
    1.8 * myAtari +
    1.4 * oppAtari +
    0.5 * komiAdj
  );
}

function orderMovesForAB(board, moves, maxBranching) {
  if (moves.length <= maxBranching) return moves;
  const grid = board.grid;
  const scored = moves.map((mv) => {
    if (mv === PASS_MOVE) return { mv, s: -100 };
    const r = (mv / 9) | 0;
    const c = mv % 9;
    let s = 3.0 - (Math.abs(r - 4) + Math.abs(c - 4)) * 0.25;
    const nbs = NEIGHBORS[mv];
    for (let i = 0; i < nbs.length; i++) {
      const nv = grid[nbs[i]];
      if (nv !== EMPTY) {
        s += 2.2;
        if (nv === -board.toPlay) {
          const { libertyCount } = groupAndLiberties(grid, nbs[i]);
          if (libertyCount === 1) s += 15.0;
          else if (libertyCount === 2) s += 4.0;
        }
      }
    }
    return { mv, s };
  });
  scored.sort((a, b) => b.s - a.s);
  return scored.slice(0, maxBranching).map((x) => x.mv);
}

export function selectAlphaBetaMove(board, depth = 2, maxBranching = 20) {
  const t0 = performance.now();
  const rootColor = board.toPlay;
  const moves = board.legalMoves(board.moveCount >= 30, true);
  const ordered = orderMovesForAB(board, moves, maxBranching);

  function negamax(b, d, alpha, beta) {
    if (d === 0 || b.isOver()) {
      return evaluateHeuristic(b, b.toPlay);
    }
    const leg = b.legalMoves(b.moveCount >= 30, true);
    const cand = orderMovesForAB(b, leg, maxBranching);
    let best = -1e9;
    for (let i = 0; i < cand.length; i++) {
      const nxt = b.play(cand[i]);
      const val = -negamax(nxt, d - 1, -beta, -alpha);
      if (val > best) best = val;
      if (val > alpha) alpha = val;
      if (alpha >= beta) break;
    }
    return best;
  }

  let bestScore = -1e9;
  let bestMoves = [ordered[0]];
  let alpha = -1e9;
  for (let i = 0; i < ordered.length; i++) {
    const mv = ordered[i];
    const nxt = board.play(mv);
    const val = -negamax(nxt, depth - 1, -1e9, -alpha);
    if (val > bestScore + 1e-6) {
      bestScore = val;
      bestMoves = [mv];
    } else if (Math.abs(val - bestScore) <= 1e-6) {
      bestMoves.push(mv);
    }
    if (val > alpha) alpha = val;
  }

  const chosen = bestMoves[(Math.random() * bestMoves.length) | 0];
  const valNorm = Math.tanh(bestScore / 15.0);
  const sign = rootColor === BLACK ? 1.0 : -1.0;

  return {
    move: chosen,
    valueToPlay: valNorm,
    valueBlack: valNorm * sign,
    winProbBlack: 0.5 * (valNorm * sign + 1.0),
    policy: null,
    ownershipBlack: null,
    scoreEstBlack: null,
    topCandidates: [{ move: chosen, prob: 1.0 }],
    sims: 0,
    elapsedMs: performance.now() - t0,
  };
}

export function selectGreedyMove(board) {
  const t0 = performance.now();
  const moves = board.legalMoves(board.moveCount >= 50, true);
  let bestScore = -1e9;
  let bestMoves = [];

  for (let i = 0; i < moves.length; i++) {
    const mv = moves[i];
    let sc = Math.random() * 0.05;
    if (mv === PASS_MOVE) {
      sc = -50;
    } else {
      const nxt = board.copy();
      const caps = nxt.playInPlace(mv);
      sc += caps * 12.0;
      const { libertyCount } = groupAndLiberties(nxt.grid, mv);
      sc += Math.min(libertyCount, 4) * 0.8;
      if (libertyCount === 1 && caps === 0) sc -= 6.0;
      const r = (mv / 9) | 0;
      const c = mv % 9;
      sc += 1.2 - (Math.abs(r - 4) + Math.abs(c - 4)) * 0.15;
    }
    if (sc > bestScore) {
      bestScore = sc;
      bestMoves = [mv];
    } else if (sc === bestScore) {
      bestMoves.push(mv);
    }
  }

  const chosen = bestMoves[(Math.random() * bestMoves.length) | 0];
  return {
    move: chosen,
    valueToPlay: 0,
    valueBlack: 0,
    winProbBlack: 0.5,
    policy: null,
    ownershipBlack: null,
    scoreEstBlack: null,
    topCandidates: [{ move: chosen, prob: 1.0 }],
    sims: 0,
    elapsedMs: performance.now() - t0,
  };
}

export function selectRandomMove(board) {
  const t0 = performance.now();
  const moves = board.legalMoves(board.moveCount >= 60, true);
  const nonPass = moves.filter((m) => m !== PASS_MOVE);
  const pool = nonPass.length > 0 ? nonPass : moves;
  const chosen = pool[(Math.random() * pool.length) | 0];
  return {
    move: chosen,
    valueToPlay: 0,
    valueBlack: 0,
    winProbBlack: 0.5,
    policy: null,
    ownershipBlack: null,
    scoreEstBlack: null,
    topCandidates: [{ move: chosen, prob: 1.0 }],
    sims: 0,
    elapsedMs: performance.now() - t0,
  };
}

/** Generate a balanced random 2-ply opening for varied AI-vs-AI spectator matches. */
export function pickBalancedOpeningMove(board) {
  // Choose from traditional 3rd-7th line intersections (indices r,c in 2..6)
  const candidates = [];
  for (let r = 2; r <= 6; r++) {
    for (let c = 2; c <= 6; c++) {
      const pt = r * 9 + c;
      if (board.grid[pt] === EMPTY && board.isLegal(pt)) {
        candidates.push(pt);
      }
    }
  }
  return candidates[(Math.random() * candidates.length) | 0];
}
