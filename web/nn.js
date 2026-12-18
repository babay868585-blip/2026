/*
 * nn.js — a small, dependency-free neural network with real backpropagation.
 *
 * This is the computational core for the 2026 Neural Lab. It is not a visual
 * simulation: `MLP` owns real weights and biases, performs forward passes,
 * computes gradients with backpropagation, and updates parameters with SGD,
 * momentum, or Adam. The 3D view reads the same arrays.
 *
 * Works in the browser (`window.NN2026`) and in Node (`require('./nn.js')`).
 */
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  if (root) root.NN2026 = api;
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  // ───────────────────────────────────────────────────────────────────────────
  // Randomness (deterministic so experiments are reproducible)
  // ───────────────────────────────────────────────────────────────────────────

  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a |= 0;
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function randn(rng) {
    let u = 0;
    let v = 0;
    while (u === 0) u = rng();
    while (v === 0) v = rng();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }

  function clamp(value, lo, hi) {
    return value < lo ? lo : value > hi ? hi : value;
  }

  function argmax(values) {
    let best = 0;
    for (let i = 1; i < values.length; i++) {
      if (values[i] > values[best]) best = i;
    }
    return best;
  }

  function zerosLikeWeights(weights) {
    return weights.map((layer) => layer.map((row) => new Float64Array(row.length)));
  }

  function zerosLikeBiases(biases) {
    return biases.map((b) => new Float64Array(b.length));
  }

  // ───────────────────────────────────────────────────────────────────────────
  // Activations and losses
  // ───────────────────────────────────────────────────────────────────────────

  function sigmoidScalar(z) {
    if (z >= 0) return 1 / (1 + Math.exp(-z));
    const e = Math.exp(z);
    return e / (1 + e);
  }

  const ACTIVATIONS = {
    tanh: {
      label: "tanh",
      f: (z) => Math.tanh(z),
      df: (_z, a) => 1 - a * a,
    },
    relu: {
      label: "ReLU",
      f: (z) => (z > 0 ? z : 0),
      df: (z) => (z > 0 ? 1 : 0),
    },
    leakyRelu: {
      label: "Leaky ReLU",
      f: (z) => (z > 0 ? z : 0.01 * z),
      df: (z) => (z > 0 ? 1 : 0.01),
    },
    sigmoid: {
      label: "sigmoid",
      f: (z) => sigmoidScalar(z),
      df: (_z, a) => a * (1 - a),
    },
  };

  const OUTPUT_ACTIVATIONS = {
    softmax: {
      label: "softmax",
      f: (z) => {
        const out = new Float64Array(z.length);
        let max = -Infinity;
        for (let i = 0; i < z.length; i++) if (z[i] > max) max = z[i];
        let sum = 0;
        for (let i = 0; i < z.length; i++) {
          out[i] = Math.exp(z[i] - max);
          sum += out[i];
        }
        for (let i = 0; i < out.length; i++) out[i] /= sum;
        return out;
      },
    },
    sigmoid: {
      label: "sigmoid",
      f: (z) => {
        const out = new Float64Array(z.length);
        for (let i = 0; i < z.length; i++) out[i] = sigmoidScalar(z[i]);
        return out;
      },
    },
    linear: {
      label: "linear",
      f: (z) => Float64Array.from(z),
    },
  };

  const LOSSES = {
    crossEntropy: { label: "cross-entropy" },
    bce: { label: "binary cross-entropy" },
    mse: { label: "MSE" },
  };

  function lossValue(kind, output, target) {
    if (kind === "crossEntropy") {
      let loss = 0;
      for (let i = 0; i < output.length; i++) {
        if (target[i]) {
          loss -= target[i] * Math.log(Math.max(output[i], 1e-12));
        }
      }
      return loss;
    }
    if (kind === "bce") {
      let loss = 0;
      for (let i = 0; i < output.length; i++) {
        const a = clamp(output[i], 1e-12, 1 - 1e-12);
        loss -= target[i] * Math.log(a) + (1 - target[i]) * Math.log(1 - a);
      }
      return loss;
    }
    if (kind === "mse") {
      let loss = 0;
      for (let i = 0; i < output.length; i++) {
        const d = output[i] - target[i];
        loss += 0.5 * d * d;
      }
      return loss;
    }
    throw new Error(`Unknown loss: ${kind}`);
  }

  function outputDelta(lossName, outputName, output, target, z) {
    const n = output.length;
    const delta = new Float64Array(n);

    // Fast paths: softmax+CE and sigmoid+BCE both reduce to (a - t).
    if (
      (lossName === "crossEntropy" && outputName === "softmax") ||
      (lossName === "bce" && outputName === "sigmoid")
    ) {
      for (let i = 0; i < n; i++) delta[i] = output[i] - target[i];
      return delta;
    }

    const dLda = new Float64Array(n);
    if (lossName === "crossEntropy") {
      for (let i = 0; i < n; i++) {
        const a = clamp(output[i], 1e-12, 1 - 1e-12);
        dLda[i] = -target[i] / a;
      }
    } else if (lossName === "bce") {
      for (let i = 0; i < n; i++) {
        const a = clamp(output[i], 1e-12, 1 - 1e-12);
        dLda[i] = -target[i] / a + (1 - target[i]) / (1 - a);
      }
    } else {
      for (let i = 0; i < n; i++) dLda[i] = output[i] - target[i];
    }

    if (outputName === "linear") {
      delta.set(dLda);
    } else if (outputName === "sigmoid") {
      for (let i = 0; i < n; i++) {
        delta[i] = dLda[i] * output[i] * (1 - output[i]);
      }
    } else if (outputName === "softmax") {
      // Jacobian-vector product for the softmax.
      let dot = 0;
      for (let i = 0; i < n; i++) dot += dLda[i] * output[i];
      for (let i = 0; i < n; i++) {
        delta[i] = output[i] * (dLda[i] - dot);
      }
    } else {
      throw new Error(`Unknown output activation: ${outputName}`);
    }
    return delta;
  }

  // ───────────────────────────────────────────────────────────────────────────
  // MLP
  // ───────────────────────────────────────────────────────────────────────────

  class MLP {
    /**
     * @param {object} options
     * @param {number[]} [options.layers] e.g. [2, 8, 8, 2]
     * @param {string} [options.activation] hidden activation name
     * @param {string} [options.outputActivation] output activation name
     * @param {string} [options.loss] loss name
     * @param {string} [options.optimizer] 'adam' | 'momentum' | 'sgd'
     * @param {number} [options.seed]
     * @param {number} [options.l2] weight decay
     * @param {number} [options.gradClip] absolute gradient clip
     */
    constructor(options = {}) {
      const {
        layers = [2, 8, 8, 2],
        activation = "tanh",
        outputActivation = "softmax",
        loss = "crossEntropy",
        optimizer = "adam",
        seed = 42,
        l2 = 0,
        gradClip = 5,
      } = options;

      if (!Array.isArray(layers) || layers.length < 2) {
        throw new Error("layers must be an array with at least input and output sizes");
      }
      for (const size of layers) {
        if (!Number.isInteger(size) || size < 1) {
          throw new Error(`Invalid layer size: ${size}`);
        }
      }
      if (!ACTIVATIONS[activation]) throw new Error(`Unknown activation: ${activation}`);
      if (!OUTPUT_ACTIVATIONS[outputActivation]) {
        throw new Error(`Unknown output activation: ${outputActivation}`);
      }
      if (!LOSSES[loss]) throw new Error(`Unknown loss: ${loss}`);
      if (loss === "crossEntropy" && outputActivation !== "softmax") {
        throw new Error("crossEntropy requires a softmax output");
      }
      if (loss === "bce" && outputActivation !== "sigmoid") {
        throw new Error("bce requires a sigmoid output");
      }
      if (!["adam", "momentum", "sgd"].includes(optimizer)) {
        throw new Error(`Unknown optimizer: ${optimizer}`);
      }

      this.layers = layers.slice();
      this.activationName = activation;
      this.outputActivationName = outputActivation;
      this.lossName = loss;
      this.optimizerName = optimizer;
      this.seed = seed;
      this.l2 = l2;
      this.gradClip = gradClip;

      this.rng = mulberry32(seed);
      this.weights = [];
      this.biases = [];
      this.gradW = [];
      this.gradB = [];
      this._initParameters();
      this.resetOptimizer();
    }

    get activation() {
      return ACTIVATIONS[this.activationName];
    }

    get outputActivation() {
      return OUTPUT_ACTIVATIONS[this.outputActivationName];
    }

    get parameterCount() {
      let count = 0;
      for (const layer of this.weights) {
        for (const row of layer) count += row.length;
      }
      for (const b of this.biases) count += b.length;
      return count;
    }

    _initParameters() {
      const he = this.activationName === "relu" || this.activationName === "leakyRelu";
      for (let l = 0; l < this.layers.length - 1; l++) {
        const fanIn = this.layers[l];
        const fanOut = this.layers[l + 1];
        const uniformLimit = Math.sqrt(6 / (fanIn + fanOut));
        const normalStd = Math.sqrt(2 / fanIn);

        const layerW = [];
        const layerGradW = [];
        for (let j = 0; j < fanOut; j++) {
          const row = new Float64Array(fanIn);
          for (let i = 0; i < fanIn; i++) {
            row[i] = he
              ? randn(this.rng) * normalStd
              : (this.rng() * 2 - 1) * uniformLimit;
          }
          layerW.push(row);
          layerGradW.push(new Float64Array(fanIn));
        }
        this.weights.push(layerW);
        this.gradW.push(layerGradW);
        this.biases.push(new Float64Array(fanOut));
        this.gradB.push(new Float64Array(fanOut));
      }
    }

    resetOptimizer() {
      this._opt = {
        t: 0,
        mW: zerosLikeWeights(this.weights),
        vW: zerosLikeWeights(this.weights),
        mB: zerosLikeBiases(this.biases),
        vB: zerosLikeBiases(this.biases),
        momW: zerosLikeWeights(this.weights),
        momB: zerosLikeBiases(this.biases),
      };
    }

    zeroGrad() {
      for (const layer of this.gradW) {
        for (const row of layer) row.fill(0);
      }
      for (const b of this.gradB) b.fill(0);
    }

    /**
     * Forward pass. Returns every layer's pre-activation and activation so the
     * 3D view can display real values.
     */
    forward(input) {
      if (input.length !== this.layers[0]) {
        throw new Error(`Expected ${this.layers[0]} inputs, got ${input.length}`);
      }
      const activations = [Float64Array.from(input)];
      const zs = [];

      for (let l = 0; l < this.weights.length; l++) {
        const prev = activations[l];
        const z = new Float64Array(this.layers[l + 1]);
        const layerW = this.weights[l];
        const layerB = this.biases[l];
        for (let j = 0; j < z.length; j++) {
          let sum = layerB[j];
          const row = layerW[j];
          for (let i = 0; i < row.length; i++) sum += row[i] * prev[i];
          z[j] = sum;
        }
        zs.push(z);

        const isOutput = l === this.weights.length - 1;
        if (isOutput) {
          // Output activations operate on the whole vector (softmax, etc.).
          activations.push(Float64Array.from(this.outputActivation.f(z)));
        } else {
          const act = this.activation;
          const a = new Float64Array(z.length);
          for (let j = 0; j < z.length; j++) a[j] = act.f(z[j]);
          activations.push(a);
        }
      }

      return {
        activations,
        zs,
        output: activations[activations.length - 1],
      };
    }

    _backwardFromForward(forwardResult, target) {
      const L = this.layers.length;
      const deltas = new Array(L);
      deltas[L - 1] = outputDelta(
        this.lossName,
        this.outputActivationName,
        forwardResult.output,
        target,
        forwardResult.zs[L - 2]
      );

      for (let l = L - 2; l >= 1; l--) {
        const nextW = this.weights[l];
        const nextDelta = deltas[l + 1];
        const z = forwardResult.zs[l - 1];
        const a = forwardResult.activations[l];
        const delta = new Float64Array(this.layers[l]);
        const act = this.activation;
        for (let j = 0; j < delta.length; j++) {
          let sum = 0;
          for (let k = 0; k < nextDelta.length; k++) {
            sum += nextW[k][j] * nextDelta[k];
          }
          delta[j] = sum * act.df(z[j], a[j]);
        }
        deltas[l] = delta;
      }
      return deltas;
    }

    _accumulateGrad(forwardResult, deltas) {
      for (let l = 0; l < this.weights.length; l++) {
        const delta = deltas[l + 1];
        const prev = forwardResult.activations[l];
        const gradLayer = this.gradW[l];
        const gradBias = this.gradB[l];
        for (let j = 0; j < delta.length; j++) {
          const d = delta[j];
          gradBias[j] += d;
          const gradRow = gradLayer[j];
          for (let i = 0; i < prev.length; i++) gradRow[i] += d * prev[i];
        }
      }
    }

    /**
     * Train on one batch. Gradients are averaged over the batch, optionally
     * regularized, clipped, and applied by the configured optimizer.
     */
    trainBatch(inputs, targets, options = {}) {
      if (inputs.length !== targets.length || inputs.length === 0) {
        throw new Error("inputs and targets must be non-empty and the same length");
      }
      const learningRate = options.learningRate ?? 0.01;
      const l2 = options.l2 ?? this.l2;

      this.zeroGrad();
      let totalLoss = 0;
      let correct = 0;

      for (let n = 0; n < inputs.length; n++) {
        const fwd = this.forward(inputs[n]);
        totalLoss += lossValue(this.lossName, fwd.output, targets[n]);
        if (argmax(fwd.output) === argmax(targets[n])) correct++;
        const deltas = this._backwardFromForward(fwd, targets[n]);
        this._accumulateGrad(fwd, deltas);
      }

      const inv = 1 / inputs.length;
      for (let l = 0; l < this.weights.length; l++) {
        const layerW = this.weights[l];
        const gradLayer = this.gradW[l];
        for (let j = 0; j < layerW.length; j++) {
          const row = layerW[j];
          const gradRow = gradLayer[j];
          for (let i = 0; i < row.length; i++) {
            let g = gradRow[i] * inv;
            if (l2 > 0) g += l2 * row[i];
            gradRow[i] = g;
          }
          this.gradB[l][j] *= inv;
        }
      }

      this._applyGradients(learningRate);

      return {
        loss: totalLoss / inputs.length,
        accuracy: correct / inputs.length,
      };
    }

    _applyGradients(learningRate) {
      const opt = this._opt;
      opt.t += 1;
      const beta1 = 0.9;
      const beta2 = 0.999;
      const eps = 1e-8;
      const momentum = 0.9;
      const clip = this.gradClip > 0 ? this.gradClip : Infinity;
      const b1t = 1 - Math.pow(beta1, opt.t);
      const b2t = 1 - Math.pow(beta2, opt.t);

      for (let l = 0; l < this.weights.length; l++) {
        const layerW = this.weights[l];
        const gradLayer = this.gradW[l];
        const mW = opt.mW[l];
        const vW = opt.vW[l];
        const momW = opt.momW[l];

        for (let j = 0; j < layerW.length; j++) {
          const row = layerW[j];
          const gradRow = gradLayer[j];
          const mRow = mW[j];
          const vRow = vW[j];
          const momRow = momW[j];

          for (let i = 0; i < row.length; i++) {
            let g = gradRow[i];
            if (g > clip) g = clip;
            else if (g < -clip) g = -clip;

            if (this.optimizerName === "sgd") {
              row[i] -= learningRate * g;
            } else if (this.optimizerName === "momentum") {
              momRow[i] = momentum * momRow[i] - learningRate * g;
              row[i] += momRow[i];
            } else {
              mRow[i] = beta1 * mRow[i] + (1 - beta1) * g;
              vRow[i] = beta2 * vRow[i] + (1 - beta2) * g * g;
              const mHat = mRow[i] / b1t;
              const vHat = vRow[i] / b2t;
              row[i] -= (learningRate * mHat) / (Math.sqrt(vHat) + eps);
            }
          }

          let gb = this.gradB[l][j];
          if (gb > clip) gb = clip;
          else if (gb < -clip) gb = -clip;

          if (this.optimizerName === "sgd") {
            this.biases[l][j] -= learningRate * gb;
          } else if (this.optimizerName === "momentum") {
            opt.momB[l][j] = momentum * opt.momB[l][j] - learningRate * gb;
            this.biases[l][j] += opt.momB[l][j];
          } else {
            opt.mB[l][j] = beta1 * opt.mB[l][j] + (1 - beta1) * gb;
            opt.vB[l][j] = beta2 * opt.vB[l][j] + (1 - beta2) * gb * gb;
            const mHat = opt.mB[l][j] / b1t;
            const vHat = opt.vB[l][j] / b2t;
            this.biases[l][j] -= (learningRate * mHat) / (Math.sqrt(vHat) + eps);
          }
        }
      }
    }

    predict(input) {
      return Array.from(this.forward(input).output);
    }

    evaluate(dataset) {
      let totalLoss = 0;
      let correct = 0;
      for (let i = 0; i < dataset.inputs.length; i++) {
        const fwd = this.forward(dataset.inputs[i]);
        totalLoss += lossValue(this.lossName, fwd.output, dataset.targets[i]);
        if (argmax(fwd.output) === argmax(dataset.targets[i])) correct++;
      }
      return {
        loss: totalLoss / dataset.inputs.length,
        accuracy: correct / dataset.inputs.length,
      };
    }

    // ── Introspection / verification helpers ─────────────────────────────────

    flatParameters() {
      const values = [];
      for (const layer of this.weights) {
        for (const row of layer) values.push(...row);
      }
      for (const b of this.biases) values.push(...b);
      return values;
    }

    setFlatParameters(values) {
      if (values.length !== this.parameterCount) {
        throw new Error(
          `Expected ${this.parameterCount} parameters, got ${values.length}`
        );
      }
      let k = 0;
      for (const layer of this.weights) {
        for (const row of layer) {
          for (let i = 0; i < row.length; i++) row[i] = values[k++];
        }
      }
      for (const b of this.biases) {
        for (let i = 0; i < b.length; i++) b[i] = values[k++];
      }
    }

    flatGradients(input, target) {
      this.zeroGrad();
      const fwd = this.forward(input);
      const deltas = this._backwardFromForward(fwd, target);
      this._accumulateGrad(fwd, deltas);
      const values = [];
      for (const layer of this.gradW) {
        for (const row of layer) values.push(...row);
      }
      for (const b of this.gradB) values.push(...b);
      return values;
    }

    loss(input, target) {
      return lossValue(this.lossName, this.forward(input).output, target);
    }

    toJSON() {
      return {
        format: "2026-mlp-v1",
        layers: this.layers.slice(),
        activation: this.activationName,
        outputActivation: this.outputActivationName,
        loss: this.lossName,
        optimizer: this.optimizerName,
        seed: this.seed,
        l2: this.l2,
        weights: this.weights.map((layer) =>
          layer.map((row) => Array.from(row))
        ),
        biases: this.biases.map((b) => Array.from(b)),
      };
    }

    static fromJSON(data) {
      if (!data || !Array.isArray(data.layers)) {
        throw new Error("Invalid model JSON");
      }
      const net = new MLP({
        layers: data.layers,
        activation: data.activation,
        outputActivation: data.outputActivation,
        loss: data.loss,
        optimizer: data.optimizer,
        seed: data.seed,
        l2: data.l2,
      });
      if (data.weights.length !== net.weights.length) {
        throw new Error("Model JSON has the wrong number of weight layers");
      }
      for (let l = 0; l < net.weights.length; l++) {
        if (data.weights[l].length !== net.weights[l].length) {
          throw new Error(`Model JSON layer ${l} has the wrong number of rows`);
        }
        for (let j = 0; j < net.weights[l].length; j++) {
          const row = data.weights[l][j];
          if (row.length !== net.weights[l][j].length) {
            throw new Error(`Model JSON layer ${l} row ${j} has the wrong size`);
          }
          net.weights[l][j].set(row);
        }
        net.biases[l].set(data.biases[l]);
      }
      net.resetOptimizer();
      return net;
    }
  }

  // ───────────────────────────────────────────────────────────────────────────
  // Datasets (2D binary classification, inputs in [-1, 1])
  // ───────────────────────────────────────────────────────────────────────────

  function clampPoint(x, y) {
    return [clamp(x, -1, 1), clamp(y, -1, 1)];
  }

  function finish(points, meta) {
    return Object.assign({}, meta, {
      points,
      inputs: points.map((p) => [p.x, p.y]),
      targets: points.map((p) => (p.label === 0 ? [1, 0] : [0, 1])),
      size: points.length,
    });
  }

  function makeXOR(options = {}) {
    const n = options.n ?? 320;
    const noise = options.noise ?? 0.09;
    const seed = options.seed ?? 11;
    const rng = mulberry32(seed);
    const corners = [
      [-0.62, -0.62],
      [-0.62, 0.62],
      [0.62, -0.62],
      [0.62, 0.62],
    ];
    const points = [];
    for (let i = 0; i < n; i++) {
      const corner = corners[i % 4];
      const x = corner[0] + randn(rng) * noise;
      const y = corner[1] + randn(rng) * noise;
      const label = x * y < 0 ? 1 : 0;
      const [cx, cy] = clampPoint(x, y);
      points.push({ x: cx, y: cy, label });
    }
    return finish(points, {
      id: "xor",
      label: "XOR",
      description: "Two diagonal classes — the classic nonlinear test.",
      hint: "Needs at least one hidden layer.",
    });
  }

  function makeCircle(options = {}) {
    const n = options.n ?? 400;
    const noise = options.noise ?? 0.035;
    const seed = options.seed ?? 22;
    const rng = mulberry32(seed);
    const points = [];
    for (let i = 0; i < n; i++) {
      const label = i % 2;
      const radius =
        label === 0
          ? Math.sqrt(rng()) * 0.38
          : 0.6 + Math.sqrt(rng()) * 0.38;
      const angle = rng() * Math.PI * 2;
      const x = radius * Math.cos(angle) + randn(rng) * noise;
      const y = radius * Math.sin(angle) + randn(rng) * noise;
      const [cx, cy] = clampPoint(x, y);
      points.push({ x: cx, y: cy, label });
    }
    return finish(points, {
      id: "circle",
      label: "Circle",
      description: "Inside versus outside a ring — a curved boundary.",
      hint: "A few hidden neurons are enough.",
    });
  }

  function makeSpiral(options = {}) {
    const n = options.n ?? 420;
    const noise = options.noise ?? 0.055;
    const seed = options.seed ?? 33;
    const rng = mulberry32(seed);
    const points = [];
    const per = Math.floor(n / 2);
    for (let c = 0; c < 2; c++) {
      for (let i = 0; i < per; i++) {
        const t = per === 1 ? 0 : i / (per - 1);
        const radius = 0.06 + t * 0.92;
        const angle = 1.8 * t * Math.PI * 2 + c * Math.PI;
        const x = radius * Math.cos(angle) + randn(rng) * noise;
        const y = radius * Math.sin(angle) + randn(rng) * noise;
        const [cx, cy] = clampPoint(x, y);
        points.push({ x: cx, y: cy, label: c });
      }
    }
    return finish(points, {
      id: "spiral",
      label: "Spiral",
      description: "Two intertwined arms — the hardest default task.",
      hint: "Use more neurons and let it train.",
    });
  }

  function makeMoons(options = {}) {
    const n = options.n ?? 380;
    const noise = options.noise ?? 0.06;
    const seed = options.seed ?? 44;
    const rng = mulberry32(seed);
    const points = [];
    const per = Math.floor(n / 2);
    for (let c = 0; c < 2; c++) {
      for (let i = 0; i < per; i++) {
        const t = per === 1 ? 0 : (i / (per - 1)) * Math.PI;
        const rawX = c === 0 ? Math.cos(t) : 1 - Math.cos(t);
        const rawY = c === 0 ? Math.sin(t) : 0.5 - Math.sin(t);
        const x = (rawX - 1) * 0.9 + randn(rng) * noise;
        const y = (rawY - 0.5) * 0.9 + randn(rng) * noise;
        const [cx, cy] = clampPoint(x, y);
        points.push({ x: cx, y: cy, label: c });
      }
    }
    return finish(points, {
      id: "moons",
      label: "Moons",
      description: "Two interleaving crescents.",
      hint: "A good test for depth.",
    });
  }

  function makeBlobs(options = {}) {
    const n = options.n ?? 360;
    const noise = options.noise ?? 0.16;
    const seed = options.seed ?? 55;
    const rng = mulberry32(seed);
    const points = [];
    for (let i = 0; i < n; i++) {
      const label = i % 2;
      const cx = label === 0 ? -0.42 : 0.42;
      const cy = label === 0 ? -0.3 : 0.3;
      const x = cx + randn(rng) * noise;
      const y = cy + randn(rng) * noise;
      const [px, py] = clampPoint(x, y);
      points.push({ x: px, y: py, label });
    }
    return finish(points, {
      id: "blobs",
      label: "Blobs",
      description: "Two separated clusters — the easy baseline.",
      hint: "Even a tiny network separates these.",
    });
  }

  const DATASETS = {
    xor: {
      label: "XOR",
      make: makeXOR,
      defaults: { hiddenLayers: 2, neurons: 8, activation: "tanh", learningRate: 0.02 },
    },
    circle: {
      label: "Circle",
      make: makeCircle,
      defaults: { hiddenLayers: 2, neurons: 10, activation: "tanh", learningRate: 0.02 },
    },
    spiral: {
      label: "Spiral",
      make: makeSpiral,
      defaults: { hiddenLayers: 2, neurons: 20, activation: "relu", learningRate: 0.01 },
    },
    moons: {
      label: "Moons",
      make: makeMoons,
      defaults: { hiddenLayers: 2, neurons: 12, activation: "tanh", learningRate: 0.02 },
    },
    blobs: {
      label: "Blobs",
      make: makeBlobs,
      defaults: { hiddenLayers: 1, neurons: 6, activation: "tanh", learningRate: 0.02 },
    },
  };

  function makeDataset(name, options = {}) {
    const entry = DATASETS[name];
    if (!entry) throw new Error(`Unknown dataset: ${name}`);
    return entry.make(options);
  }

  // ───────────────────────────────────────────────────────────────────────────
  // Finite-difference gradient check
  // ───────────────────────────────────────────────────────────────────────────

  function gradientCheck(net, input, target, epsilon = 1e-5) {
    const analytic = net.flatGradients(input, target);
    const params = net.flatParameters();
    const numeric = new Array(params.length);
    const probe = params.slice();
    let maxAbsError = 0;
    let maxRelError = 0;

    for (let k = 0; k < params.length; k++) {
      const original = probe[k];
      probe[k] = original + epsilon;
      net.setFlatParameters(probe);
      const lossPlus = net.loss(input, target);
      probe[k] = original - epsilon;
      net.setFlatParameters(probe);
      const lossMinus = net.loss(input, target);
      probe[k] = original;
      net.setFlatParameters(probe);

      numeric[k] = (lossPlus - lossMinus) / (2 * epsilon);
      const absError = Math.abs(numeric[k] - analytic[k]);
      const relError =
        absError / Math.max(1e-8, Math.abs(numeric[k]) + Math.abs(analytic[k]));
      if (absError > maxAbsError) maxAbsError = absError;
      if (relError > maxRelError) maxRelError = relError;
    }

    return { analytic, numeric, maxAbsError, maxRelError };
  }

  return {
    MLP,
    ACTIVATIONS,
    OUTPUT_ACTIVATIONS,
    LOSSES,
    DATASETS,
    makeDataset,
    makeXOR,
    makeCircle,
    makeSpiral,
    makeMoons,
    makeBlobs,
    mulberry32,
    randn,
    clamp,
    argmax,
    gradientCheck,
  };
});
