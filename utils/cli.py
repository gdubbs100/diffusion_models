import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from utils.model_training import Trainer, NoisePredictionTrainer
from utils.simulate import Simulator, NoiseModelSimulator, DDPMSimulator, DDIMSimulator
from utils.noise_scheduler import NoiseScheduler, LinearNoiseScheduler, DDPMNoiseScheduler

@dataclass
class ModelSpec:
    """Everything that makes a model type its own thing: how it's trained, and how
    its predictions are simulated."""
    trainer: type[Trainer]
    simulator: type[Simulator]
    noise_scheduler: type[NoiseScheduler]

## The single place model types live. Add a new one here (after writing its Trainer
## in utils/model_training.py and its to_velocity in utils/simulate.py) and it shows
## up as a --model choice automatically.
MODEL_REGISTRY: dict[str, ModelSpec] = {
    "noise": ModelSpec(NoisePredictionTrainer, NoiseModelSimulator, LinearNoiseScheduler),
    "ddpm": ModelSpec(NoisePredictionTrainer , DDPMSimulator, DDPMNoiseScheduler),
    "ddim": ModelSpec(NoisePredictionTrainer , DDIMSimulator, DDPMNoiseScheduler)
    ## "velocity": ModelSpec(VelocityTrainer, velocity_to_velocity),
    ## "sample":   ModelSpec(SamplePredictionTrainer, sample_to_velocity),
    ## "score":    ModelSpec(ScoreTrainer, score_to_velocity),  # see notes in those two files
}

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a diffusion model on the toy circle dataset.")

    p.add_argument("--model", choices=list(MODEL_REGISTRY), default="noise",
                   help="which diffusion parameterisation to train")

    ## data
    p.add_argument("--num-samples", type=int, default=256 * 4, help="number of point clouds")
    p.add_argument("--points-per-sample", type=int, default=100, help="points in each cloud")
    p.add_argument("--batch-size", type=int, default=256)

    ## optimisation
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--lr", type=float, default=1e-3)

    ## sampling / video
    p.add_argument("--sim-steps", type=int, default=100,
                   help="number of simulation steps; for DDPM this is also the noise-schedule length T")
    p.add_argument("--sim-particles", type=int, default=400, help="points in the simulated cloud")

    ## logging
    p.add_argument("--out-dir", default="runs", help="where run folders are written")
    p.add_argument("--seed", type=int, default=0)

    ## DDIM simulator params
    p.add_argument("--diffusion_coef", default=0.0, type=float, help="Diffusion coefficient for DDIM - 0.0 indicates deterministic, 1.0 is DDPM")
    p.add_argument("--stride", default = 1, type=int, help="subsamples sim-steps from DDPM noise schedule for faster sampling")

    return p.parse_args(argv)

def log_args(args: argparse.Namespace, log_dir: str | Path, filename: str = "args.json") -> Path:
    """Write the parsed argparse arguments to a JSON file in the given log folder."""
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / filename
    with open(path, "w") as f:
        json.dump(vars(args), f, indent=2)
    return path
