from abc import ABC, abstractmethod
import math
import torch
from torch import Tensor

class NoiseScheduler(ABC):

    @classmethod
    @abstractmethod
    def from_args(cls, args) -> "NoiseScheduler":
        """Build the scheduler, pulling whatever it needs out of the CLI args."""
        ...

    @abstractmethod
    def __call__(
            self,
            t: Tensor
        ) -> Tensor:
        ...

class LinearNoiseScheduler(NoiseScheduler):

    @classmethod
    def from_args(cls, args) -> "LinearNoiseScheduler":
        return cls()

    def __call__(
            self,
            t: Tensor
        ) -> Tensor:
        return t, 1 - t


class DDPMNoiseScheduler(NoiseScheduler):

    # beta_min is fixed; beta_max is derived from T so the terminal alpha_bar_T ~= ETA.
    # From ln(alpha_bar_T) ~= -sum(beta) = -T*(beta_min+beta_max)/2 = ln(ETA), solving
    # for beta_max gives the expression below (see the T*beta_max ~ 2*ln(1/ETA) rule).
    BETA_MIN = 1.0e-4
    ETA = 0.01

    @classmethod
    def from_args(cls, args) -> "DDPMNoiseScheduler":
        return cls(T=args.sim_steps)

    def __init__(self, T: int):
        beta_min = self.BETA_MIN
        beta_max = 2 * math.log(1 / self.ETA) / T - beta_min
        self.beta = torch.linspace(beta_min, beta_max, T)
        self.alpha_bar = (1 - self.beta).cumprod(dim = 0)
        self.T = T
        self.beta_min, self.beta_max = beta_min, beta_max

    def __call__(
            self,
            t: Tensor
        ) -> Tensor:
        # convert 0-1 representation of t in trainer to int
        idx = self.t_to_index(t) 
        alpha_bar_t = self.alpha_bar[idx].reshape_as(t)
        return torch.sqrt(alpha_bar_t), torch.sqrt(1 - alpha_bar_t)
    
    def t_to_index(self, t: Tensor) -> Tensor:
        """
        Converts t to index and maintains t=1 being the data dist
        At t = 0 -> idx = T - 1
        At t = 1 -> idx = 0
        Note noise schedule takes indices 0..T-1
        """
        return ((1 - t).flatten() * (self.T - 1)).round().int()

    def index_to_t(self, idx: Tensor) -> Tensor:
        """
        Inverse of t_to_index
        """
        return 1 - idx/(self.T - 1)





