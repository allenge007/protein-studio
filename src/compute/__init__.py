"""Thin compute provider client layer for Flywheel v8 delegating orchestration to compute-hub."""

from .composite import CompositeComputeBackend
from .hub_client import ComputeHubClient, ComputeHubError
from .hub_provider import ComputeHubProvider
from .protocol import (
    ComputeProvider,
    build_compute_backend,
    register_provider,
)
from .ssh_provider import SSHClusterProvider

__all__ = [
    "CompositeComputeBackend",
    "ComputeHubClient",
    "ComputeHubError",
    "ComputeHubProvider",
    "ComputeProvider",
    "SSHClusterProvider",
    "build_compute_backend",
    "register_provider",
]
