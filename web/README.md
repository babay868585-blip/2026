# 2026 Neural Lab

A real neural network that trains in your browser and is rendered in 3D — no
CDN, no build step, no dependencies.

- `nn.js` — dependency-free MLP core: forward pass, backpropagation, SGD /
  momentum / Adam, five 2D datasets, JSON serialization, and finite-difference
  gradient checking. Works in the browser (`window.NN2026`) and Node
  (`require('./nn.js')`).
- `neural_network.html` — live training UI with a custom Canvas 2D perspective
  renderer, decision surface, loss chart, and neuron inspector.
- `nn.test.cjs` — Node test suite (`node:test`, zero dependencies).

## Run

Open `neural_network.html` directly in a browser (the scripts are plain
`<script>` tags, so `file://` works). Or serve the folder:

```bash
python3 -m http.server 8080 --directory web
# then open http://localhost:8080/neural_network.html
```

Deep-link to a dataset with `?dataset=spiral` (or `#moons`).

## What is real

`index.html` in the parent folder is a decorative Three.js particle network:
its nodes and edges are random and nothing is computed. This lab replaces that
with an actual model:

- Every edge is an entry in `net.weights[layer][to][from]`.
- Every node glow is the live activation from a forward pass on the selected
  sample.
- Edge thickness is `|weight|`, color is weight sign (or last gradient), and
  node rings show bias magnitude and sign.
- Training runs `trainBatch` → backprop → optimizer update in a time-budgeted
  animation loop. Loss, accuracy, gradient norm, and the decision surface are
  computed from the model, not scripted.

The "backprop ✓" badge on load runs a finite-difference gradient check on a
small network; the relative error is shown in the badge tooltip.

## Controls

- **Dataset** — XOR, Circle, Spiral, Moons, Blobs (each sets sensible defaults).
- **Hidden layers / Neurons** — up to 3 hidden layers and 24 neurons per layer.
- **Activation / Optimizer / Learning rate / Batch size**.
- **Pause / Step / Reset** — keyboard: `space` train/pause, `s` step, `r` reset.
- **Probe** — click any neuron to see its activation, bias, and strongest
  incoming/outgoing weights; hover for a tooltip.
- **Decision surface** — 44×44 grid evaluated by the current network, with
  misclassified samples ringed in white.
- **Export / Import** — save trained weights as JSON and load them back.
- **Camera** — drag to orbit, scroll to zoom, `View` to reset.

## Core API

```js
const NN = require("./web/nn.js");

const data = NN.makeDataset("xor");
const net = new NN.MLP({
  layers: [2, 8, 8, 2],
  activation: "tanh",
  optimizer: "adam",
  seed: 42,
});

for (let step = 0; step < 300; step++) {
  const batch = data.inputs.slice(0, 32).map((_, i) => i);
  net.trainBatch(
    batch.map((i) => data.inputs[i]),
    batch.map((i) => data.targets[i]),
    { learningRate: 0.02 }
  );
}

console.log(net.evaluate(data)); // { loss, accuracy }
const saved = net.toJSON();
const restored = NN.MLP.fromJSON(saved);
```

`MLP` supports `forward`, `predict`, `trainBatch`, `evaluate`, `toJSON`,
`fromJSON`, and `resetOptimizer`. `NN.gradientCheck(net, input, target)` returns
the maximum relative error against central finite differences.

## Tests

Requires Node 18+ (tested on Node 20):

```bash
node --test web/nn.test.cjs
```

The suite covers gradient checks across activations/losses, XOR convergence,
optimizer behavior, serialization round-trips, determinism, and dataset
integrity.
