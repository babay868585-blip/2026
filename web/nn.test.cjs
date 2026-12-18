"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");

const {
  MLP,
  DATASETS,
  makeDataset,
  makeXOR,
  gradientCheck,
  mulberry32,
} = require("./nn.js");

test("backprop matches finite differences for softmax + cross-entropy", () => {
  const data = makeXOR({ n: 8 });
  const net = new MLP({
    layers: [2, 4, 2],
    activation: "tanh",
    outputActivation: "softmax",
    loss: "crossEntropy",
    seed: 7,
  });
  const check = gradientCheck(net, data.inputs[0], data.targets[0], 1e-5);
  assert.ok(check.maxAbsError < 1e-6, `max abs error ${check.maxAbsError}`);
  assert.ok(check.maxRelError < 1e-5, `max rel error ${check.maxRelError}`);
});

test("backprop matches finite differences for sigmoid + BCE", () => {
  const data = makeXOR({ n: 8 });
  const net = new MLP({
    layers: [2, 4, 2],
    activation: "sigmoid",
    outputActivation: "sigmoid",
    loss: "bce",
    seed: 9,
  });
  const check = gradientCheck(net, data.inputs[1], data.targets[1], 1e-5);
  assert.ok(check.maxAbsError < 1e-6, `max abs error ${check.maxAbsError}`);
  assert.ok(check.maxRelError < 1e-5, `max rel error ${check.maxRelError}`);
});

test("backprop matches finite differences for MSE with a softmax output", () => {
  const data = makeXOR({ n: 8 });
  const net = new MLP({
    layers: [2, 3, 2],
    activation: "relu",
    outputActivation: "softmax",
    loss: "mse",
    seed: 13,
  });
  const check = gradientCheck(net, data.inputs[2], data.targets[2], 1e-5);
  assert.ok(check.maxAbsError < 1e-6, `max abs error ${check.maxAbsError}`);
});

test("a real network learns XOR from gradients", () => {
  const data = makeXOR();
  const net = new MLP({
    layers: [2, 8, 8, 2],
    activation: "tanh",
    optimizer: "adam",
    seed: 1,
  });

  const before = net.evaluate(data);
  assert.ok(before.accuracy <= 0.7, "untrained XOR accuracy should be near chance");

  // Deterministic epoch-shuffled batches.
  const rng = mulberry32(123);
  const batchSize = 32;
  let order = Array.from({ length: data.size }, (_, i) => i);
  let cursor = 0;

  for (let step = 0; step < 300; step++) {
    if (cursor + batchSize > order.length) {
      for (let i = order.length - 1; i > 0; i--) {
        const j = Math.floor(rng() * (i + 1));
        [order[i], order[j]] = [order[j], order[i]];
      }
      cursor = 0;
    }
    const batch = order.slice(cursor, cursor + batchSize);
    cursor += batchSize;
    net.trainBatch(
      batch.map((i) => data.inputs[i]),
      batch.map((i) => data.targets[i]),
      { learningRate: 0.02 }
    );
  }

  const after = net.evaluate(data);
  assert.ok(after.accuracy >= 0.98, `expected >= 98% accuracy, got ${after.accuracy}`);
  assert.ok(after.loss < 0.1, `expected loss < 0.1, got ${after.loss}`);
});

test("training updates parameters and reduces loss on a fixed batch", () => {
  const data = makeDataset("circle", { n: 64 });
  const net = new MLP({
    layers: [2, 8, 2],
    activation: "tanh",
    optimizer: "adam",
    seed: 5,
  });
  const paramsBefore = net.flatParameters();
  const lossBefore = net.evaluate(data).loss;

  for (let i = 0; i < 80; i++) {
    net.trainBatch(data.inputs, data.targets, { learningRate: 0.02 });
  }

  const paramsAfter = net.flatParameters();
  const lossAfter = net.evaluate(data).loss;

  assert.notDeepEqual(paramsBefore, paramsAfter);
  assert.ok(lossAfter < lossBefore, `loss should drop: ${lossBefore} -> ${lossAfter}`);
});

test("softmax outputs a probability distribution", () => {
  const net = new MLP({ layers: [2, 6, 6, 2], seed: 3 });
  const output = net.forward([0.4, -0.8]).output;
  assert.equal(output.length, 2);
  assert.ok(output[0] >= 0 && output[0] <= 1);
  assert.ok(output[1] >= 0 && output[1] <= 1);
  assert.ok(Math.abs(output[0] + output[1] - 1) < 1e-12);
});

test("JSON round-trip preserves architecture and predictions", () => {
  const net = new MLP({
    layers: [2, 5, 3, 2],
    activation: "tanh",
    optimizer: "adam",
    seed: 3,
  });
  const copy = MLP.fromJSON(JSON.parse(JSON.stringify(net.toJSON())));

  assert.deepEqual(copy.layers, net.layers);
  assert.equal(copy.activationName, net.activationName);
  assert.equal(copy.optimizerName, net.optimizerName);

  for (const input of [
    [0.3, -0.7],
    [-0.9, 0.2],
    [0, 0],
  ]) {
    assert.deepEqual(copy.predict(input), net.predict(input));
  }
  assert.deepEqual(copy.weights, net.weights);
});

test("the same seed gives identical initialization and output", () => {
  const a = new MLP({ layers: [2, 6, 2], seed: 77 });
  const b = new MLP({ layers: [2, 6, 2], seed: 77 });
  const c = new MLP({ layers: [2, 6, 2], seed: 78 });

  assert.deepEqual(a.predict([0.3, -0.7]), b.predict([0.3, -0.7]));
  assert.notDeepEqual(a.flatParameters(), c.flatParameters());
});

test("datasets are bounded, balanced, and one-hot encoded", () => {
  for (const name of Object.keys(DATASETS)) {
    const data = makeDataset(name);
    assert.ok(data.size > 100, `${name} should have a useful number of points`);
    assert.equal(data.inputs.length, data.size);
    assert.equal(data.targets.length, data.size);

    let class0 = 0;
    let class1 = 0;
    for (let i = 0; i < data.size; i++) {
      const [x, y] = data.inputs[i];
      assert.ok(x >= -1 && x <= 1, `${name} x out of range: ${x}`);
      assert.ok(y >= -1 && y <= 1, `${name} y out of range: ${y}`);

      const target = data.targets[i];
      assert.equal(target.length, 2);
      assert.ok(
        (target[0] === 1 && target[1] === 0) ||
          (target[0] === 0 && target[1] === 1),
        `${name} target is not one-hot`
      );
      if (data.points[i].label === 0) class0++;
      else class1++;
    }
    const ratio = class0 / data.size;
    assert.ok(
      ratio > 0.4 && ratio < 0.6,
      `${name} is imbalanced: ${class0} vs ${class1}`
    );
  }
});
