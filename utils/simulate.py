import torch
from torch.nn import Module
from torch import Tensor
from typing import Callable
from utils.noise_scheduler import NoiseScheduler, DDPMNoiseScheduler

from abc import ABC, abstractmethod

## A "to_velocity" turns whatever the model predicts into the velocity dXt/dt of the
## linear interpolant, so a single Euler sampler can drive every model type.


## noise prediction: with x_t = t*x0 + (1-t)*noise the velocity is (x_t - noise)/t.
noise_to_velocity = lambda out, Xt, t: (Xt - out) / t

## --- velocities for the other model types (uncomment alongside their trainer) -----
## velocity / flow-matching: the model already predicts the velocity.
## velocity_to_velocity: ToVelocity = lambda out, Xt, t: out
##
## sample / x0 prediction: velocity is (x0 - x_t)/(1-t).
## sample_to_velocity: ToVelocity = lambda out, Xt, t: (out - Xt) / (1 - t)
##
## score prediction: convert score -> velocity, e.g. roughly Xt + sigma(t)**2 * score
## style terms -- needs the same sigma(t) you add to the noise scheduler for training.
class Simulator(ABC):

    @classmethod
    @abstractmethod
    def from_args(cls, args, noise_scheduler: NoiseScheduler) -> "Simulator":
        """Build the simulator from the CLI args and the scheduler used for training."""
        ...

    @abstractmethod
    def simulate(self, X0: Tensor, model: Module) -> Tensor:
        """Run the reverse process and return the whole trajectory (frames, N, dims)."""
        ...


class NoiseModelSimulator(Simulator):
    """
    Basic class designed to predict noise.
    Requires a specified velocity function
    default is: (x_t - noise)/t.
    """

    def __init__(
            self,
            velocity_fn: Callable[[Tensor, Tensor, Tensor], Tensor] = noise_to_velocity,
            num_steps: int = 100,
        ):
        self.velocity_fn = velocity_fn
        self.num_steps = num_steps

    @classmethod
    def from_args(cls, args, noise_scheduler: NoiseScheduler | None) -> "NoiseModelSimulator":
        # the Euler step count is a free knob here, so it comes straight from the CLI
        return cls(num_steps=args.sim_steps)

    @torch.no_grad()
    def simulate(
            self,
            X0: Tensor,
            model: Module,
            t_start: float = 0.05,
    ) -> Tensor:
        """
        Euler-integrate the samples from t_start up to t=1 and return the whole
        trajectory, shape (num_steps + 1, N, dims), so it can be animated.
        """
        t = torch.tensor([t_start]).expand(X0.size(0), X0.size(1), 1)
        h = torch.tensor([(1.0 - t_start) / self.num_steps])
        Xt = X0.clone()
        trajectory = [Xt.clone()]
        for _ in range(self.num_steps):
            Xt = Xt + h * self.velocity_fn(model(Xt, t), Xt, t)
            t = t + h
            trajectory.append(Xt.clone())
        return torch.stack(trajectory)

class DDPMSimulator(Simulator):

    def __init__(
            self, 
            noise_schedule: DDPMNoiseScheduler
        ):

        self.noise_schedule = noise_schedule

    @classmethod
    def from_args(cls, args, noise_scheduler: NoiseScheduler) -> "DDPMSimulator":
        return cls(noise_schedule=noise_scheduler)

    @torch.no_grad()
    def simulate(
            self,
            X0: Tensor,
            model: Module,
        ) -> Tensor:
        # DDPM takes exactly one reverse step per schedule entry, so T is the source of truth. 
        T = self.noise_schedule.T
        Xt = X0.clone()
        trajectory = [Xt.clone()]
        
        for idx in range(T - 1, -1, -1):
            # final iter has 0 noise injection
            z = torch.zeros_like(Xt) if idx == 0 else torch.randn_like(Xt)

            # match index i to t
            t = torch.full((Xt.size(0), Xt.size(1), 1), self.noise_schedule.index_to_t(idx))
            (
                drift_weight, 
                noise_model_weight, 
                diffusion_weight
            ) = self.calc_simulation_weights(idx)
            Xt = drift_weight * (Xt - noise_model_weight * model(Xt, t)) + diffusion_weight * z

            trajectory.append(Xt.clone())
        return torch.stack(trajectory)
    
    def calc_simulation_weights(self, idx: int) -> Tensor:
        beta = self.noise_schedule.beta[idx]
        alpha_bar = self.noise_schedule.alpha_bar[idx]
        drift_weight = (1 / torch.sqrt(1 - beta))
        noise_model_weight = (beta / (torch.sqrt(1 - alpha_bar)))
        diffusion_weight = torch.sqrt(beta)
        return drift_weight, noise_model_weight, diffusion_weight


class DDIMSimulator(Simulator):

    def __init__(self, diffusion_coef: float, stride: int, noise_schedule: DDPMNoiseScheduler):
        self.diffusion_coef = diffusion_coef
        self.stride = stride
        self.noise_schedule = noise_schedule

    @classmethod
    def from_args(cls, args, noise_scheduler: NoiseScheduler) -> "DDPMSimulator":
        return cls(diffusion_coef = args.diffusion_coef, stride = args.stride, noise_schedule=noise_scheduler)

    @torch.no_grad()
    def simulate(
            self,
            X0: Tensor,
            model: Module,
        ) -> Tensor:
        # DDPM takes exactly one reverse step per schedule entry, so T is the source of truth. 
        T = self.noise_schedule.T
        indices = list(range(T - 1, 0, -self.stride)) + [0]
        next_indices = indices[1:] + [None]
        Xt = X0.clone()
        trajectory = [Xt.clone()]
        
        for idx, prev_idx in zip(indices, next_indices):
            # final iter has 0 noise injection
            z = torch.zeros_like(Xt) if idx == 0 else torch.randn_like(Xt)

            # match index i to t
            t = torch.full((Xt.size(0), Xt.size(1), 1), self.noise_schedule.index_to_t(idx))
            noise_estimate = model(Xt, t)

            alpha_bar_t = self.noise_schedule.alpha_bar[idx]
            alpha_bar_t_min_1 = torch.ones_like(alpha_bar_t) if prev_idx is None else self.noise_schedule.alpha_bar[prev_idx]
            sigma_t = self.diffusion_coef * torch.sqrt((1 - alpha_bar_t_min_1)/(1-alpha_bar_t))*torch.sqrt((1 - alpha_bar_t/alpha_bar_t_min_1))

            X0_hat = (Xt - torch.sqrt(1 - alpha_bar_t) * noise_estimate) / torch.sqrt(alpha_bar_t)
            Xt = torch.sqrt(alpha_bar_t_min_1) * X0_hat + torch.sqrt(1 - alpha_bar_t_min_1 - sigma_t**2) * noise_estimate + sigma_t * z

            trajectory.append(Xt.clone())
        return torch.stack(trajectory)

