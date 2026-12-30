"""Environment, reproducibility, device, and checkpoint utilities."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _environment_kwargs(
    max_episode_steps: Optional[int], render_mode: Optional[str]
) -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {}
    if max_episode_steps is not None:
        kwargs["max_episode_steps"] = max_episode_steps
    if render_mode is not None:
        kwargs["render_mode"] = render_mode
    return kwargs


def make_env(
    env_id: str,
    seed: int = 0,
    max_episode_steps: Optional[int] = None,
    render_mode: Optional[str] = None,
):
    """Create one Gymnasium environment, importing Gymnasium lazily."""
    import gymnasium as gym

    env = gym.make(
        env_id, **_environment_kwargs(max_episode_steps, render_mode)
    )
    env.action_space.seed(seed)
    return env


def make_vector_env(
    env_id: str,
    num_envs: int,
    seed: int,
    max_episode_steps: Optional[int] = None,
):
    """Create and reset a synchronous vectorized set of independent envs."""
    import gymnasium as gym

    def make_one(index: int):
        def init_env():
            env = gym.make(
                env_id,
                **_environment_kwargs(max_episode_steps, None),
            )
            env.action_space.seed(seed + index)
            return env

        return init_env

    envs = gym.vector.SyncVectorEnv(
        [make_one(index) for index in range(num_envs)],
        # Gymnasium 1.1's default is NEXT_STEP. SAME_STEP returns the
        # reset observation immediately and final_obs in infos, matching
        # the transition layout expected by RolloutBuffer.
        autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
    )
    observations, _ = envs.reset(
        seed=[seed + index for index in range(num_envs)]
    )
    return envs, observations


def _valid_observation(value, shape: Tuple[int, ...]) -> bool:
    try:
        array = np.asarray(value, dtype=np.float32)
        return array.shape == shape and bool(np.isfinite(array).all())
    except (TypeError, ValueError):
        return False


def extract_final_observations(infos, next_observations, dones: np.ndarray) -> np.ndarray:
    """Replace auto-reset observations with final observations for done envs.

    Gymnasium 1.1 SAME_STEP stores them in ``infos['final_obs']``; older
    vector APIs use ``final_observation``. Fallback handling for list-based
    infos and ``final_info`` also supports small custom vector wrappers.
    """
    next_observations = np.asarray(next_observations)
    final_observations = next_observations.copy()
    dones = np.asarray(dones, dtype=bool).reshape(-1)
    if not dones.any():
        return final_observations

    observation_shape = next_observations.shape[1:]
    for index in np.flatnonzero(dones):
        candidate = None
        if isinstance(infos, dict):
            for key in ("final_observation", "final_obs"):
                raw = infos.get(key)
                if raw is not None:
                    try:
                        candidate = raw[index]
                    except (IndexError, KeyError, TypeError):
                        candidate = None
                    if candidate is not None:
                        break
        elif isinstance(infos, (list, tuple)) and index < len(infos):
            info = infos[index]
            if isinstance(info, dict):
                candidate = info.get("final_observation", info.get("final_obs"))

        if candidate is None and isinstance(infos, dict):
            final_info = infos.get("final_info")
            if isinstance(final_info, (list, tuple)) and index < len(final_info):
                info = final_info[index]
                if isinstance(info, dict):
                    candidate = info.get("final_observation", info.get("final_obs"))

        if candidate is not None and _valid_observation(candidate, observation_shape):
            final_observations[index] = candidate

    return final_observations


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def capture_rng_state() -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: Dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if torch.cuda.is_available() and state.get("cuda") is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(path: Path, payload: Dict[str, Any]) -> None:
    """Atomically write a checkpoint so an interrupted save is not corrupted."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_checkpoint(path: str, map_location="cpu") -> Dict[str, Any]:
    """Load a trusted checkpoint across old and new PyTorch versions."""
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def resolve_checkpoint_path(reference: str, checkpoint_dir: Path) -> Path:
    if reference == "auto":
        latest = checkpoint_dir / "latest.pt"
        if not latest.exists():
            raise FileNotFoundError(f"No checkpoint found at {latest}")
        return latest
    path = Path(reference)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint does not exist: {path}")
    return path
