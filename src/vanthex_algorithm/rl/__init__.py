"""Dependency-free reinforcement-learning math utilities."""
from .math import generalized_advantage_estimation, normalize_advantages, ppo_clipped_objective
__all__ = ["generalized_advantage_estimation", "normalize_advantages", "ppo_clipped_objective"]
