// Language-Conditioned ACT + CVAE Inference Engine (continuous 3-DOF actions)
//
// Adapted from session 2 exp 9 for continuous vx/vy/omega output.
// CNN spatial tokens + language token + CVAE z token + Transformer encoder/decoder
// + action chunking (K=5). No sigmoid — outputs raw continuous actions.

import { ACTION_LIMITS } from './car.js';

export class ContinuousInference {
  constructor() {
    this.model = null;
    this.backend = null;
    this.lastPrediction = { vx: 0, vy: 0, omega: 0 };
    this.actionChunkQueue = [];
    this.ws = null;
    this._pendingResolve = null;
  }

  get isLoaded() {
    return this.model !== null || this.backend === 'server';
  }

  async loadJSONModel(file) {
    const text = await file.text();
    const data = JSON.parse(text);

    if (data.format === 'language_conditioned_act_cvae' || data.format === 'language_conditioned_act') {
      this.model = new LangACTModel(data);
      this.backend = 'json';
      this.actionChunkQueue = [];
      // Self-test
      try {
        const sz = data.img_size || 128;
        const dummy = new Float32Array(3 * sz * sz);
        for (let i = 0; i < dummy.length; i++) dummy[i] = Math.random();
        const out = this.model.forward(dummy, 0);
        console.log('ACT self-test OK, first action:', out[0].toFixed(3), out[1].toFixed(3), out[2].toFixed(3));
      } catch (e) { console.error('ACT self-test FAILED:', e); }
      const vae = data.use_vae ? '+CVAE' : '';
      return { type: `ACT+Lang${vae} (${(data.num_params/1000).toFixed(0)}K, K=${data.chunk_size})` };
    }
    throw new Error('Unknown model format: ' + data.format);
  }

  async connectServer(url) {
    if (!url.startsWith('http') && !url.startsWith('ws')) url = 'http://' + url;
    const wsUrl = url.replace(/^http/, 'ws').replace(/\/$/, '') + '/ws';
    return new Promise((resolve, reject) => {
      const ws = new WebSocket(wsUrl);
      ws.onopen = () => {
        this.ws = ws; this.backend = 'server'; this.model = null;
        ws.onmessage = (e) => { const d = JSON.parse(e.data); if (this._pendingResolve) { this._pendingResolve(d); this._pendingResolve = null; } };
        resolve({ type: 'server', url });
      };
      ws.onerror = () => reject(new Error('Cannot connect'));
      ws.onclose = () => { this.backend = null; this.ws = null; };
    });
  }

  predict(imageTensor, languageId, imageBase64) {
    if (this.backend === 'json' && this.model) return this._predictLocal(imageTensor, languageId);
    if (this.backend === 'server' && this.ws && this.ws.readyState === 1) return this._predictServer(imageBase64, languageId);
    return null;
  }

  _predictLocal(imageTensor, languageId) {
    // Queue-based chunking: dequeue cached actions first (free).
    // When empty, run a full forward pass and refill.
    if (this.actionChunkQueue.length > 0) {
      this.lastPrediction = this.actionChunkQueue.shift();
      return this.lastPrediction;
    }

    if (!imageTensor) return this.lastPrediction;

    const output = this.model.forward(imageTensor, languageId);
    const K = this.model.chunkSize;
    const A = this.model.actionDim;
    const actions = [];
    for (let k = 0; k < K; k++) {
      actions.push({
        vx:    clamp(output[k * A + 0], -ACTION_LIMITS.MAX_VX,    ACTION_LIMITS.MAX_VX),
        vy:    clamp(output[k * A + 1], -ACTION_LIMITS.MAX_VY,    ACTION_LIMITS.MAX_VY),
        omega: clamp(output[k * A + 2], -ACTION_LIMITS.MAX_OMEGA, ACTION_LIMITS.MAX_OMEGA),
      });
    }

    this.actionChunkQueue = actions.slice(1);
    this.lastPrediction = actions[0];
    return this.lastPrediction;
  }

  _predictServer(imageBase64, languageId) {
    if (!imageBase64 || this._pendingResolve) return this.lastPrediction;
    this.ws.send(JSON.stringify({ image: imageBase64, language_id: languageId }));
    this._pendingResolve = (data) => {
      this.lastPrediction = {
        vx:    clamp(data.vx    ?? 0, -ACTION_LIMITS.MAX_VX,    ACTION_LIMITS.MAX_VX),
        vy:    clamp(data.vy    ?? 0, -ACTION_LIMITS.MAX_VY,    ACTION_LIMITS.MAX_VY),
        omega: clamp(data.omega ?? 0, -ACTION_LIMITS.MAX_OMEGA, ACTION_LIMITS.MAX_OMEGA),
      };
    };
    return this.lastPrediction;
  }

  clearChunkQueue() { this.actionChunkQueue = []; }
}

function clamp(v, lo, hi) { return v < lo ? lo : v > hi ? hi : v; }

// ============================================================
// Language-Conditioned ACT: spatial tokens + lang + z + Transformer
// Full forward pass in pure JS (no dependencies).
// ============================================================

class LangACTModel {
  constructor(data) {
    this.chunkSize = data.chunk_size;
    this.actionDim = data.action_dim;
    this.dModel = data.d_model;
    this.nHeads = data.n_heads;
    this.nEncLayers = data.n_enc_layers;
    this.nDecLayers = data.n_dec_layers;
    this.nSpatial = data.n_spatial_tokens || 64;
    this.imgSize = data.img_size || 128;
    this.nConvLayers = data.n_conv_layers || 4;
    this.numIntents = data.num_intents || 2;
    this.useVae = data.use_vae || false;
    this.latentDim = data.latent_dim || 0;

    this.w = {};
    for (const [key, val] of Object.entries(data.weights)) {
      this.w[key] = { shape: val.shape, data: new Float32Array(val.data) };
    }
  }

  forward(imageTensor, languageId) {
    const D = this.dModel;
    const S = this.nSpatial;
    const sz = this.imgSize;

    // 1. CNN backbone (4 layers)
    let x = this._conv2d(imageTensor, 3, sz, sz, 'conv1', 16, 2);
    x = this._relu(x);
    x = this._conv2d(x, 16, sz/2, sz/2, 'conv2', 32, 2);
    x = this._relu(x);
    x = this._conv2d(x, 32, sz/4, sz/4, 'conv3', 64, 2);
    x = this._relu(x);
    x = this._conv2d(x, 64, sz/8, sz/8, 'conv4', 64, 2);
    x = this._relu(x);

    // 2. Spatial tokens: project + positional encoding
    const spatialTokens = new Float32Array(S * D);
    const posD = this.w['spatial_pos'].data;
    const projW = this.w['spatial_proj.weight'].data;
    const projB = this.w['spatial_proj.bias'].data;
    for (let s = 0; s < S; s++) {
      const feat = new Float32Array(64);
      for (let c = 0; c < 64; c++) feat[c] = x[c * S + s];
      for (let d = 0; d < D; d++) {
        let sum = projB[d];
        for (let j = 0; j < 64; j++) sum += feat[j] * projW[d * 64 + j];
        spatialTokens[s * D + d] = sum + posD[s * D + d];
      }
    }

    // 3. Language token
    const langW = this.w['lang_embed.weight'].data;
    const langToken = new Float32Array(D);
    for (let d = 0; d < D; d++) langToken[d] = langW[languageId * D + d];

    // 4. Encoder: [spatial(64), lang(1), z(1)] = 66 tokens
    let nEnc = S + 2;
    const encInput = new Float32Array(nEnc * D);
    encInput.set(spatialTokens, 0);
    encInput.set(langToken, S * D);
    // z=0 at inference -> z_proj output is just the bias
    const zProjB = this.w['z_proj.bias'].data;
    for (let d = 0; d < D; d++) encInput[(S + 1) * D + d] = zProjB[d];

    let memory = encInput;
    for (let layer = 0; layer < this.nEncLayers; layer++) {
      memory = this._encoderLayer(memory, nEnc, D, layer);
    }

    // 5. Decoder: action queries + lang injection
    const K = this.chunkSize;
    const rawQ = this.w['action_queries'].data;
    let decoded = new Float32Array(K * D);
    for (let k = 0; k < K; k++) {
      for (let d = 0; d < D; d++) decoded[k * D + d] = rawQ[k * D + d] + langToken[d];
    }
    for (let layer = 0; layer < this.nDecLayers; layer++) {
      decoded = this._decoderLayer(decoded, K, memory, nEnc, D, layer);
    }

    // 6. Action head: raw continuous output (no sigmoid)
    const output = new Float32Array(K * this.actionDim);
    for (let k = 0; k < K; k++) {
      const qVec = decoded.subarray(k * D, (k + 1) * D);
      let h = this._linear(qVec, 'action_head.0', D, D);
      h = this._relu(h);
      const out = this._linear(h, 'action_head.2', D, this.actionDim);
      output.set(out, k * this.actionDim);
    }
    return output;
  }

  // --- Transformer building blocks ---

  _encoderLayer(input, nTokens, D, idx) {
    const p = `transformer_encoder.layers.${idx}`;
    let attn = this._mha(input, input, input, nTokens, nTokens, D, `${p}.self_attn`);
    let res = this._add(input, attn, nTokens * D);
    let normed = this._layerNorm(res, nTokens, D, `${p}.norm1`);
    const ffDim = this.w[`${p}.linear1.bias`].data.length;
    let ff = this._linearTokens(normed, `${p}.linear1`, D, ffDim, nTokens);
    ff = this._relu(ff);
    ff = this._linearTokens(ff, `${p}.linear2`, ffDim, D, nTokens);
    res = this._add(normed, ff, nTokens * D);
    return this._layerNorm(res, nTokens, D, `${p}.norm2`);
  }

  _decoderLayer(tgt, nTgt, mem, nMem, D, idx) {
    const p = `transformer_decoder.layers.${idx}`;
    let attn = this._mha(tgt, tgt, tgt, nTgt, nTgt, D, `${p}.self_attn`);
    let res = this._add(tgt, attn, nTgt * D);
    let n1 = this._layerNorm(res, nTgt, D, `${p}.norm1`);
    let cross = this._mha(n1, mem, mem, nTgt, nMem, D, `${p}.multihead_attn`);
    res = this._add(n1, cross, nTgt * D);
    let n2 = this._layerNorm(res, nTgt, D, `${p}.norm2`);
    const ffDim = this.w[`${p}.linear1.bias`].data.length;
    let ff = this._linearTokens(n2, `${p}.linear1`, D, ffDim, nTgt);
    ff = this._relu(ff);
    ff = this._linearTokens(ff, `${p}.linear2`, ffDim, D, nTgt);
    res = this._add(n2, ff, nTgt * D);
    return this._layerNorm(res, nTgt, D, `${p}.norm3`);
  }

  _mha(query, key, value, nQ, nKV, D, prefix) {
    const nH = this.nHeads, hD = D / nH, scale = 1 / Math.sqrt(hD);
    const inW = this.w[`${prefix}.in_proj_weight`].data;
    const inB = this.w[`${prefix}.in_proj_bias`].data;
    const Q = this._proj(query, nQ, D, inW, inB, 0);
    const K = this._proj(key, nKV, D, inW, inB, D);
    const V = this._proj(value, nKV, D, inW, inB, 2 * D);
    const attnOut = new Float32Array(nQ * D);
    for (let h = 0; h < nH; h++) {
      const hOff = h * hD;
      for (let q = 0; q < nQ; q++) {
        let maxS = -Infinity;
        const scores = new Float32Array(nKV);
        for (let k = 0; k < nKV; k++) {
          let dot = 0;
          for (let d = 0; d < hD; d++) dot += Q[q * D + hOff + d] * K[k * D + hOff + d];
          scores[k] = dot * scale;
          if (scores[k] > maxS) maxS = scores[k];
        }
        let expSum = 0;
        for (let k = 0; k < nKV; k++) { scores[k] = Math.exp(scores[k] - maxS); expSum += scores[k]; }
        for (let k = 0; k < nKV; k++) scores[k] /= expSum;
        for (let d = 0; d < hD; d++) {
          let sum = 0;
          for (let k = 0; k < nKV; k++) sum += scores[k] * V[k * D + hOff + d];
          attnOut[q * D + hOff + d] = sum;
        }
      }
    }
    const outW = this.w[`${prefix}.out_proj.weight`].data;
    const outB = this.w[`${prefix}.out_proj.bias`].data;
    const output = new Float32Array(nQ * D);
    for (let t = 0; t < nQ; t++) for (let o = 0; o < D; o++) {
      let s = outB[o]; for (let i = 0; i < D; i++) s += attnOut[t * D + i] * outW[o * D + i]; output[t * D + o] = s;
    }
    return output;
  }

  _proj(input, nT, D, inW, inB, off) {
    const o = new Float32Array(nT * D);
    for (let t = 0; t < nT; t++) for (let oo = 0; oo < D; oo++) {
      let s = inB[off + oo]; for (let i = 0; i < D; i++) s += input[t * D + i] * inW[(off + oo) * D + i]; o[t * D + oo] = s;
    }
    return o;
  }

  _layerNorm(input, nT, D, prefix) {
    const g = this.w[`${prefix}.weight`].data, b = this.w[`${prefix}.bias`].data;
    const o = new Float32Array(nT * D);
    for (let t = 0; t < nT; t++) {
      let m = 0; for (let i = 0; i < D; i++) m += input[t * D + i]; m /= D;
      let v = 0; for (let i = 0; i < D; i++) { const d = input[t * D + i] - m; v += d * d; } v /= D;
      const inv = 1 / Math.sqrt(v + 1e-5);
      for (let i = 0; i < D; i++) o[t * D + i] = g[i] * (input[t * D + i] - m) * inv + b[i];
    }
    return o;
  }

  _add(a, b, len) { const o = new Float32Array(len); for (let i = 0; i < len; i++) o[i] = a[i] + b[i]; return o; }

  _conv2d(input, inC, inH, inW, name, outC, stride) {
    const weight = this.w[`${name}.weight`].data, bias = this.w[`${name}.bias`].data;
    const outH = Math.floor(inH / stride), outW = Math.floor(inW / stride);
    const output = new Float32Array(outC * outH * outW);
    for (let oc = 0; oc < outC; oc++) for (let oh = 0; oh < outH; oh++) for (let ow = 0; ow < outW; ow++) {
      let sum = bias[oc];
      for (let ic = 0; ic < inC; ic++) for (let kh = 0; kh < 3; kh++) {
        const ih = oh * stride + kh - 1; if (ih < 0 || ih >= inH) continue;
        for (let kw = 0; kw < 3; kw++) { const iw = ow * stride + kw - 1; if (iw < 0 || iw >= inW) continue;
          sum += input[ic * inH * inW + ih * inW + iw] * weight[oc * inC * 9 + ic * 9 + kh * 3 + kw]; }
      }
      output[oc * outH * outW + oh * outW + ow] = sum;
    }
    return output;
  }

  _linear(input, prefix, inD, outD) {
    const w = this.w[`${prefix}.weight`].data, b = this.w[`${prefix}.bias`].data;
    const o = new Float32Array(outD);
    for (let oo = 0; oo < outD; oo++) { let s = b[oo]; for (let i = 0; i < inD; i++) s += input[i] * w[oo * inD + i]; o[oo] = s; }
    return o;
  }

  _linearTokens(input, prefix, inD, outD, nT) {
    const w = this.w[`${prefix}.weight`].data, b = this.w[`${prefix}.bias`].data;
    const o = new Float32Array(nT * outD);
    for (let t = 0; t < nT; t++) for (let oo = 0; oo < outD; oo++) {
      let s = b[oo]; for (let i = 0; i < inD; i++) s += input[t * inD + i] * w[oo * inD + i]; o[t * outD + oo] = s;
    }
    return o;
  }

  _relu(a) { const o = new Float32Array(a.length); for (let i = 0; i < a.length; i++) o[i] = Math.max(0, a[i]); return o; }
}
