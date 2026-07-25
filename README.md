# diffusion_models
create some basic diffusion models and learn what they are about

## Running

Train a model with `main.py`, e.g.:

```bash
python main.py --model noise --epochs 500 --lr 1e-3 --sim-steps 100
```

This trains on the toy circle dataset and drops a timestamped folder in `runs/`
with the loss plot (`loss.png`), the weights (`model.pt`), the run config
(`args.json`), and a GIF of the sampling process (`simulation.gif`). Run
`python main.py --help` for all the flags (dataset size, batch size, learning
rate, sim steps, seed, ...).

## Algorithms

Both models train the *same* network to predict the noise mixed into a sample;
they differ in the noise schedule used to corrupt the data and in how the
reverse process is simulated. Pick one with `--model`:

- **`noise`** — a flow-matching-style setup. The forward process is the linear
  interpolant `x_t = t*x0 + (1-t)*noise` (`LinearNoiseScheduler`), and sampling
  Euler-integrates a velocity field from noise (`t=0`) to data (`t=1`). The
  noise prediction is turned into that velocity via `(x_t - noise)/t`.

- **`ddpm`** — a standard DDPM. The forward process uses a linear `beta`
  schedule of length `T` with `alpha_bar = cumprod(1 - beta)`
  (`DDPMNoiseScheduler`), and sampling runs the usual ancestral reverse steps,
  one per schedule entry, injecting fresh Gaussian noise at every step except
  the last. Here `--sim-steps` sets `T`, so it drives both the schedule length
  and the number of reverse steps.

## Adding a new model type

A model type is three pieces, bundled into a `ModelSpec` and registered in
`utils/cli.py`. Once registered it shows up as a `--model` choice (and in
`--help`) automatically.

**1. A `NoiseScheduler`** in `utils/noise_scheduler.py` — subclass
`NoiseScheduler` and implement `from_args` plus `__call__(t) -> (alpha, beta)`,
the coefficients used to build the noised sample `alpha*x0 + beta*noise`.
`LinearNoiseScheduler` (returns `t, 1 - t`) and `DDPMNoiseScheduler` are the
worked examples.

**2. A `Trainer`** in `utils/model_training.py` — subclass `Trainer` and
implement `prediction_and_target`, which noises the sample, runs the model, and
returns `(prediction, target)` for the loss. `NoisePredictionTrainer` (targets
the noise) is reused by both current models; skeletons for velocity / x0 / score
targets live as comments beside it.

**3. A `Simulator`** in `utils/simulate.py` — subclass `Simulator` and implement
`from_args` and `simulate`, which runs the reverse process and returns the whole
trajectory `(frames, N, dims)` so it can be animated. `NoiseModelSimulator`
(Euler on a velocity field) and `DDPMSimulator` (ancestral sampling) are the
examples.

**Register it** in `utils/cli.py` by adding one line to `MODEL_REGISTRY`:

```python
MODEL_REGISTRY: dict[str, ModelSpec] = {
    "noise": ModelSpec(NoisePredictionTrainer, NoiseModelSimulator, LinearNoiseScheduler),
    "ddpm":  ModelSpec(NoisePredictionTrainer, DDPMSimulator, DDPMNoiseScheduler),
    "mymodel": ModelSpec(MyTrainer, MySimulator, MyNoiseScheduler),
}
```

> **Score prediction** is the one that needs a bit more: the target is roughly
> `-noise / sigma(t)`, so you'll first want to give the scheduler a `sigma(t)`
> (the noise std at time `t`), possibly swap the plain MSE for a sigma-weighted
> loss, and convert score → velocity in the simulator. See the notes in
> `utils/model_training.py` and `utils/simulate.py`.
