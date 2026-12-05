"""Privileged movement evidence for training curriculum, never actor inputs."""
import torch


def moving_samples(command_xy, velocity_xy, standing, min_command):
    norm = torch.linalg.vector_norm(command_xy, dim=-1)
    eligible = (norm >= min_command) & ~standing
    denom = norm.clamp_min(min_command)
    relative_error = torch.linalg.vector_norm(velocity_xy - command_xy, dim=-1) / denom
    progress = (velocity_xy * command_xy).sum(dim=-1) / denom.square()
    finite = torch.isfinite(relative_error) & torch.isfinite(progress)
    # Invalid telemetry cannot produce successful curriculum evidence.
    relative_error = torch.where(finite, relative_error, torch.full_like(relative_error, 1.e6))
    progress = torch.where(finite, progress, torch.zeros_like(progress))
    return eligible, relative_error, progress
