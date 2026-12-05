/**
 * Pure-JS Float32Array neural network inference engine matching GammaGo PyTorch models:
 *   - ConvNet (plain 3x3 conv stack + optional KataGo GlobalPoolBias + SpatialHeads)
 *   - MiniResNet (3x3 stem + ResBlocks with optional GlobalPoolBias + SpatialHeads)
 *   - MLPNet (flattened fully-connected trunk + optional LayerNorm + value/policy heads)
 *
 * Supports GroupNorm, BatchNorm2d, Identity, ReLU, SiLU, GELU, Tanh, Sigmoid,
 * spatial & FC policy heads, global-pool & conv-FC value heads, and auxiliary
 * 81-point ownership + continuous score heads.
 */

import { BOARD_SIZE, NUM_ACTIONS, NUM_POINTS } from "./board.js";
import { SYM_ACTION_FWD, applySymmetryPlanes } from "./features.js";

function applyActivationInPlace(buf, name) {
  const act = (name || "relu").toLowerCase();
  const n = buf.length;
  if (act === "relu") {
    for (let i = 0; i < n; i++) {
      if (buf[i] < 0) buf[i] = 0;
    }
  } else if (act === "silu") {
    for (let i = 0; i < n; i++) {
      const x = buf[i];
      buf[i] = x / (1.0 + Math.exp(-x));
    }
  } else if (act === "sigmoid") {
    for (let i = 0; i < n; i++) {
      buf[i] = 1.0 / (1.0 + Math.exp(-buf[i]));
    }
  } else if (act === "tanh") {
    for (let i = 0; i < n; i++) {
      buf[i] = Math.tanh(buf[i]);
    }
  } else if (act === "gelu") {
    // Exact GELU via erf approximation (Abramowitz & Stegun, max err < 1.5e-7)
    const invSqrt2 = 0.7071067811865475;
    for (let i = 0; i < n; i++) {
      const x = buf[i];
      const ax = Math.abs(x * invSqrt2);
      const t = 1.0 / (1.0 + 0.3275911 * ax);
      const erfAbs =
        1.0 -
        (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t +
          0.254829592) *
          t) *
          Math.exp(-ax * ax);
      const erf = x >= 0 ? erfAbs : -erfAbs;
      buf[i] = 0.5 * x * (1.0 + erf);
    }
  }
  return buf;
}

function groupCountFor(channels) {
  let g = 8;
  while (g > 1 && channels % g !== 0) g >>= 1;
  return g;
}

function applyGroupNormInPlace(buf, channels, weight, bias, eps = 1e-5) {
  const groups = groupCountFor(channels);
  const cPerG = channels / groups;
  const groupLen = cPerG * NUM_POINTS;

  for (let g = 0; g < groups; g++) {
    const start = g * groupLen;
    let sum = 0.0;
    for (let i = 0; i < groupLen; i++) sum += buf[start + i];
    const mean = sum / groupLen;

    let varSum = 0.0;
    for (let i = 0; i < groupLen; i++) {
      const d = buf[start + i] - mean;
      varSum += d * d;
    }
    const invStd = 1.0 / Math.sqrt(varSum / groupLen + eps);

    const cStart = g * cPerG;
    for (let c = 0; c < cPerG; c++) {
      const ch = cStart + c;
      const w = weight ? weight[ch] : 1.0;
      const b = bias ? bias[ch] : 0.0;
      const scale = w * invStd;
      const shift = b - mean * scale;
      const off = ch * NUM_POINTS;
      for (let p = 0; p < NUM_POINTS; p++) {
        buf[off + p] = buf[off + p] * scale + shift;
      }
    }
  }
  return buf;
}

function applyBatchNormInPlace(buf, channels, weight, bias, runningMean, runningVar, eps = 1e-5) {
  for (let c = 0; c < channels; c++) {
    const invStd = 1.0 / Math.sqrt(runningVar[c] + eps);
    const scale = (weight ? weight[c] : 1.0) * invStd;
    const shift = (bias ? bias[c] : 0.0) - runningMean[c] * scale;
    const off = c * NUM_POINTS;
    for (let p = 0; p < NUM_POINTS; p++) {
      buf[off + p] = buf[off + p] * scale + shift;
    }
  }
  return buf;
}

function applyLayerNormInPlace(buf, weight, bias, eps = 1e-5) {
  const n = buf.length;
  let sum = 0.0;
  for (let i = 0; i < n; i++) sum += buf[i];
  const mean = sum / n;
  let varSum = 0.0;
  for (let i = 0; i < n; i++) {
    const d = buf[i] - mean;
    varSum += d * d;
  }
  const invStd = 1.0 / Math.sqrt(varSum / n + eps);
  for (let i = 0; i < n; i++) {
    buf[i] = (buf[i] - mean) * invStd * (weight ? weight[i] : 1.0) + (bias ? bias[i] : 0.0);
  }
  return buf;
}

/** Conv2d 3x3 with padding=1 on fixed 9x9 spatial planes. */
function conv3x3Pad1(input, cIn, cOut, weight, bias, outBuf = null) {
  const out = outBuf || new Float32Array(cOut * NUM_POINTS);
  const H = BOARD_SIZE;
  const W = BOARD_SIZE;

  for (let oc = 0; oc < cOut; oc++) {
    const oBase = oc * NUM_POINTS;
    const bVal = bias ? bias[oc] : 0.0;
    out.fill(bVal, oBase, oBase + NUM_POINTS);

    const wOcBase = oc * cIn * 9;
    for (let ic = 0; ic < cIn; ic++) {
      const iBase = ic * NUM_POINTS;
      const wBase = wOcBase + ic * 9;
      const w0 = weight[wBase];
      const w1 = weight[wBase + 1];
      const w2 = weight[wBase + 2];
      const w3 = weight[wBase + 3];
      const w4 = weight[wBase + 4];
      const w5 = weight[wBase + 5];
      const w6 = weight[wBase + 6];
      const w7 = weight[wBase + 7];
      const w8 = weight[wBase + 8];

      // Center row + boundary-checked rows
      for (let r = 0; r < H; r++) {
        const rowOff = r * W;
        const oRow = oBase + rowOff;
        const iRow = iBase + rowOff;
        const hasUp = r > 0;
        const hasDown = r < H - 1;
        const iUp = iRow - W;
        const iDown = iRow + W;

        // c = 0 (no left neighbor)
        let acc = w4 * input[iRow] + w5 * input[iRow + 1];
        if (hasUp) acc += w1 * input[iUp] + w2 * input[iUp + 1];
        if (hasDown) acc += w7 * input[iDown] + w8 * input[iDown + 1];
        out[oRow] += acc;

        // Interior columns c = 1..7 (unrolled, zero bounds checks)
        for (let c = 1; c < W - 1; c++) {
          let s =
            w3 * input[iRow + c - 1] +
            w4 * input[iRow + c] +
            w5 * input[iRow + c + 1];
          if (hasUp) {
            s +=
              w0 * input[iUp + c - 1] +
              w1 * input[iUp + c] +
              w2 * input[iUp + c + 1];
          }
          if (hasDown) {
            s +=
              w6 * input[iDown + c - 1] +
              w7 * input[iDown + c] +
              w8 * input[iDown + c + 1];
          }
          out[oRow + c] += s;
        }

        // c = 8 (no right neighbor)
        const cLast = W - 1;
        let accR = w3 * input[iRow + cLast - 1] + w4 * input[iRow + cLast];
        if (hasUp) accR += w0 * input[iUp + cLast - 1] + w1 * input[iUp + cLast];
        if (hasDown) accR += w6 * input[iDown + cLast - 1] + w7 * input[iDown + cLast];
        out[oRow + cLast] += accR;
      }
    }
  }
  return out;
}

/** Conv2d 1x1 on fixed 9x9 spatial planes. */
function conv1x1(input, cIn, cOut, weight, bias, outBuf = null) {
  const out = outBuf || new Float32Array(cOut * NUM_POINTS);
  for (let oc = 0; oc < cOut; oc++) {
    const oBase = oc * NUM_POINTS;
    const bVal = bias ? bias[oc] : 0.0;
    out.fill(bVal, oBase, oBase + NUM_POINTS);
    const wOcBase = oc * cIn;
    for (let ic = 0; ic < cIn; ic++) {
      const w = weight[wOcBase + ic];
      const iBase = ic * NUM_POINTS;
      for (let p = 0; p < NUM_POINTS; p++) {
        out[oBase + p] += w * input[iBase + p];
      }
    }
  }
  return out;
}

function linear(input, inDim, outDim, weight, bias, outBuf = null) {
  const out = outBuf || new Float32Array(outDim);
  for (let o = 0; o < outDim; o++) {
    let acc = bias ? bias[o] : 0.0;
    const wBase = o * inDim;
    for (let i = 0; i < inDim; i++) {
      acc += weight[wBase + i] * input[i];
    }
    out[o] = acc;
  }
  return out;
}

function globalPoolMeanMax(x, channels, outBuf = null) {
  const g = outBuf || new Float32Array(2 * channels);
  for (let c = 0; c < channels; c++) {
    const base = c * NUM_POINTS;
    let sum = 0.0;
    let mx = -Infinity;
    for (let p = 0; p < NUM_POINTS; p++) {
      const v = x[base + p];
      sum += v;
      if (v > mx) mx = v;
    }
    g[c] = sum / NUM_POINTS;
    g[channels + c] = mx;
  }
  return g;
}

function applyGlobalPoolBiasInPlace(x, channels, fcW, fcB) {
  const pooled = globalPoolMeanMax(x, channels);
  const biasVec = linear(pooled, 2 * channels, channels, fcW, fcB);
  for (let c = 0; c < channels; c++) {
    const b = biasVec[c];
    const base = c * NUM_POINTS;
    for (let p = 0; p < NUM_POINTS; p++) {
      x[base + p] += b;
    }
  }
  return x;
}

export class GammaGoNet {
  constructor(meta, buffer) {
    this.meta = meta;
    this.id = meta.id;
    this.algorithm = meta.algorithm;
    this.dualHead = Boolean(meta.dualHead);
    this.inChannels = meta.inChannels;
    this.useGoPlanes = Boolean(meta.useGoPlanes);
    this.cfg = meta.modelCfg || {};
    this.type = (this.cfg.type || "cnn").toLowerCase();
    this.activation = (this.cfg.activation || "relu").toLowerCase();
    this.norm = (this.cfg.norm || "group").toLowerCase();
    this.globalPool = Boolean(this.cfg.global_pool);
    this.auxHeads = Boolean(this.cfg.aux_heads);
    this.spatialPolicy = Boolean(this.cfg.spatial_policy);
    this.channels = this.cfg.channels || 16;
    this.valueHidden = this.cfg.value_hidden || 64;

    // Slice zero-copy Float32Array views for every named tensor
    this.t = Object.create(null);
    const flat = new Float32Array(buffer);
    for (const [key, info] of Object.entries(meta.tensors)) {
      this.t[key] = flat.subarray(info.offset, info.offset + info.length);
    }

    // Reusable symmetry transform scratch buffer
    this._symScratch = new Float32Array(this.inChannels * NUM_POINTS);
  }

  _applyNorm(buf, channels, prefix) {
    if (this.norm === "none" || this.norm === "identity" || this.norm === "") {
      return buf;
    }
    if (this.norm === "group") {
      return applyGroupNormInPlace(buf, channels, this.t[`${prefix}.weight`], this.t[`${prefix}.bias`]);
    }
    if (this.norm === "batch") {
      return applyBatchNormInPlace(
        buf,
        channels,
        this.t[`${prefix}.weight`],
        this.t[`${prefix}.bias`],
        this.t[`${prefix}.running_mean`],
        this.t[`${prefix}.running_var`]
      );
    }
    throw new Error(`Unsupported norm: ${this.norm}`);
  }

  _forwardConvNetTrunk(x) {
    const numLayers = this.cfg.num_layers || 4;
    const ch = this.channels;
    let h = x;
    let cIn = this.inChannels;
    for (let i = 0; i < numLayers; i++) {
      const convIdx = i * 3;
      const normIdx = i * 3 + 1;
      h = conv3x3Pad1(h, cIn, ch, this.t[`trunk.${convIdx}.weight`], this.t[`trunk.${convIdx}.bias`]);
      this._applyNorm(h, ch, `trunk.${normIdx}`);
      applyActivationInPlace(h, this.activation);
      cIn = ch;
    }
    if (this.globalPool && this.t["global_bias.fc.weight"]) {
      applyGlobalPoolBiasInPlace(h, ch, this.t["global_bias.fc.weight"], this.t["global_bias.fc.bias"]);
    }
    return h;
  }

  _forwardResNetTrunk(x) {
    const numBlocks = this.cfg.num_blocks || 2;
    const ch = this.channels;
    let h = conv3x3Pad1(x, this.inChannels, ch, this.t["stem.0.weight"], this.t["stem.0.bias"]);
    this._applyNorm(h, ch, "stem.1");
    applyActivationInPlace(h, this.activation);

    for (let b = 0; b < numBlocks; b++) {
      const p = `blocks.${b}`;
      let out = conv3x3Pad1(h, ch, ch, this.t[`${p}.conv1.weight`], this.t[`${p}.conv1.bias`]);
      this._applyNorm(out, ch, `${p}.norm1`);
      applyActivationInPlace(out, this.activation);
      if (this.globalPool && this.t[`${p}.global_bias.fc.weight`]) {
        applyGlobalPoolBiasInPlace(
          out,
          ch,
          this.t[`${p}.global_bias.fc.weight`],
          this.t[`${p}.global_bias.fc.bias`]
        );
      }
      out = conv3x3Pad1(out, ch, ch, this.t[`${p}.conv2.weight`], this.t[`${p}.conv2.bias`]);
      this._applyNorm(out, ch, `${p}.norm2`);
      for (let i = 0; i < out.length; i++) out[i] += h[i];
      applyActivationInPlace(out, this.activation);
      h = out;
    }
    return h;
  }

  _forwardSpatialHeads(h) {
    const ch = this.channels;
    const vhDim = this.valueHidden;
    let vh;
    let value;

    if (this.globalPool && this.t["heads.value_trunk.0.weight"]) {
      const g = globalPoolMeanMax(h, ch);
      vh = linear(g, 2 * ch, vhDim, this.t["heads.value_trunk.0.weight"], this.t["heads.value_trunk.0.bias"]);
      applyActivationInPlace(vh, this.activation);
      const vRaw = linear(vh, vhDim, 1, this.t["heads.value_out.weight"], this.t["heads.value_out.bias"]);
      value = Math.tanh(vRaw[0]);
    } else {
      const vc = conv1x1(h, ch, 2, this.t["heads.value_conv.0.weight"], this.t["heads.value_conv.0.bias"]);
      this._applyNorm(vc, 2, "heads.value_conv.1");
      applyActivationInPlace(vc, this.activation);
      vh = linear(vc, 2 * NUM_POINTS, vhDim, this.t["heads.value_fc.1.weight"], this.t["heads.value_fc.1.bias"]);
      applyActivationInPlace(vh, this.activation);
      const vRaw = linear(vh, vhDim, 1, this.t["heads.value_fc.3.weight"], this.t["heads.value_fc.3.bias"]);
      value = Math.tanh(vRaw[0]);
    }

    let logits = null;
    if (this.dualHead) {
      if (this.spatialPolicy && this.t["heads.policy_board_conv.weight"]) {
        const boardLogits = conv1x1(
          h,
          ch,
          1,
          this.t["heads.policy_board_conv.weight"],
          this.t["heads.policy_board_conv.bias"]
        );
        // Mean pool over 9x9 for pass logit
        const meanCh = new Float32Array(ch);
        for (let c = 0; c < ch; c++) {
          let s = 0.0;
          const off = c * NUM_POINTS;
          for (let p = 0; p < NUM_POINTS; p++) s += h[off + p];
          meanCh[c] = s / NUM_POINTS;
        }
        const passRaw = linear(
          meanCh,
          ch,
          1,
          this.t["heads.policy_pass_fc.weight"],
          this.t["heads.policy_pass_fc.bias"]
        );
        logits = new Float32Array(NUM_ACTIONS);
        logits.set(boardLogits, 0);
        logits[NUM_POINTS] = passRaw[0];
      } else if (this.t["heads.policy_conv.0.weight"]) {
        const pc = conv1x1(h, ch, 2, this.t["heads.policy_conv.0.weight"], this.t["heads.policy_conv.0.bias"]);
        this._applyNorm(pc, 2, "heads.policy_conv.1");
        applyActivationInPlace(pc, this.activation);
        logits = linear(
          pc,
          2 * NUM_POINTS,
          NUM_ACTIONS,
          this.t["heads.policy_fc.weight"],
          this.t["heads.policy_fc.bias"]
        );
      }
    }

    let ownership = null;
    let score = null;
    if (this.auxHeads && this.t["heads.ownership_conv.weight"] && this.t["heads.score_head.weight"]) {
      ownership = conv1x1(
        h,
        ch,
        1,
        this.t["heads.ownership_conv.weight"],
        this.t["heads.ownership_conv.bias"]
      );
      for (let i = 0; i < NUM_POINTS; i++) ownership[i] = Math.tanh(ownership[i]);
      const scRaw = linear(vh, vhDim, 1, this.t["heads.score_head.weight"], this.t["heads.score_head.bias"]);
      score = Math.tanh(scRaw[0]);
    }

    return { logits, value, ownership, score };
  }

  _forwardMLP(x) {
    const hiddenDims = this.cfg.hidden_dims || [60];
    const useLn = Boolean(this.cfg.use_layernorm);
    let h = x;
    let idx = 1; // trunk.0 is nn.Flatten()
    let prevDim = this.inChannels * NUM_POINTS;
    for (const hDim of hiddenDims) {
      h = linear(h, prevDim, hDim, this.t[`trunk.${idx}.weight`], this.t[`trunk.${idx}.bias`]);
      idx += 1;
      if (useLn) {
        applyLayerNormInPlace(h, this.t[`trunk.${idx}.weight`], this.t[`trunk.${idx}.bias`]);
        idx += 1;
      }
      applyActivationInPlace(h, this.activation);
      idx += 1;
      prevDim = hDim;
    }
    const vRaw = linear(h, prevDim, 1, this.t["value_head.weight"], this.t["value_head.bias"]);
    const value = Math.tanh(vRaw[0]);
    let logits = null;
    if (this.dualHead && this.t["policy_head.weight"]) {
      logits = linear(h, prevDim, NUM_ACTIONS, this.t["policy_head.weight"], this.t["policy_head.bias"]);
    }
    return { logits, value, ownership: null, score: null };
  }

  forwardWithAux(inputFloat32) {
    if (this.type === "mlp") {
      return this._forwardMLP(inputFloat32);
    }
    const h =
      this.type === "resnet"
        ? this._forwardResNetTrunk(inputFloat32)
        : this._forwardConvNetTrunk(inputFloat32);
    return this._forwardSpatialHeads(h);
  }

  /**
   * Evaluate state with 1..8 dihedral symmetry averaging.
   * Returns { logits, value, ownership, score } in the original board orientation.
   */
  evaluateSymmetries(stateFloat32, numSyms = 1) {
    const n = Math.max(1, Math.min(8, numSyms | 0));
    if (n === 1) {
      return this.forwardWithAux(stateFloat32);
    }

    let accVal = 0.0;
    let accScore = 0.0;
    let hasScore = false;
    let accLogits = null;
    let accOwn = null;

    for (let sid = 0; sid < n; sid++) {
      const symInput =
        sid === 0
          ? stateFloat32
          : applySymmetryPlanes(stateFloat32, this.inChannels, sid, this._symScratch);
      const res = this.forwardWithAux(symInput);
      accVal += res.value;
      if (res.score !== null) {
        accScore += res.score;
        hasScore = true;
      }
      const fwd = SYM_ACTION_FWD[sid];
      if (res.logits !== null) {
        if (!accLogits) accLogits = new Float64Array(NUM_ACTIONS);
        for (let a = 0; a < NUM_ACTIONS; a++) {
          accLogits[a] += res.logits[fwd[a]];
        }
      }
      if (res.ownership !== null) {
        if (!accOwn) accOwn = new Float64Array(NUM_POINTS);
        for (let p = 0; p < NUM_POINTS; p++) {
          accOwn[p] += res.ownership[fwd[p]];
        }
      }
    }

    let outLogits = null;
    if (accLogits) {
      outLogits = new Float32Array(NUM_ACTIONS);
      for (let a = 0; a < NUM_ACTIONS; a++) outLogits[a] = accLogits[a] / n;
    }
    let outOwn = null;
    if (accOwn) {
      outOwn = new Float32Array(NUM_POINTS);
      for (let p = 0; p < NUM_POINTS; p++) outOwn[p] = accOwn[p] / n;
    }
    return {
      logits: outLogits,
      value: accVal / n,
      ownership: outOwn,
      score: hasScore ? accScore / n : null,
    };
  }
}
