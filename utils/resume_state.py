"""Epoch-boundary training checkpoints. Inference still uses the plain EMA files."""

import os
import random
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist


def _rng_state(device):
    name, keys, pos, has_gauss, cached = np.random.get_state()
    # Avoid numpy pickle globals so torch.load(weights_only=True) works.
    return {
        "python": random.getstate(),
        "numpy": (name, keys.tolist(), int(pos), int(has_gauss), float(cached)),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def _restore_rng(state, device):
    random.setstate(state["python"])
    name, keys, pos, has_gauss, cached = state["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), pos, has_gauss, cached))
    torch.set_rng_state(state["torch"])
    if device.type == "cuda" and state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], device)


def _atomic_save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=".resume-", suffix=".tmp", delete=False
    ) as stream:
        temp = Path(stream.name)
        try:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def save_resume(path, *, epoch, model, ema, optimizer, scaler, history, settings, device):
    """Save the training state and the RNG state from each rank."""
    local = _rng_state(device)
    states = [local]
    if dist.is_initialized():
        states = [None] * dist.get_world_size()
        dist.all_gather_object(states, local)
        if dist.get_rank() != 0:
            return
    payload = {
        "format": "mm-gru-resume-v1",
        "epoch": epoch,
        "model": model.state_dict(),
        "ema": ema.ema.state_dict(),
        "updates": ema.updates,
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "best_loss": min(history["losses"]),
        "history": history,
        "settings": settings,
        "rng_states": states,
    }
    _atomic_save(payload, path)


def read_resume(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("format") != "mm-gru-resume-v1":
        raise ValueError("Use --resume with a resume_last.pth training state")
    return payload


def restore_resume(payload, *, model, ema, optimizer, scaler, settings, device):
    for name in ("optimizer_type", "freeze_batch", "unfreeze_batch", "train_size"):
        if payload["settings"][name] != settings[name]:
            raise ValueError(
                f"Resume setting mismatch: {name} expected {payload['settings'][name]}"
            )
    model.load_state_dict(payload["model"], strict=True)
    ema.ema.load_state_dict(payload["ema"], strict=True)
    ema.updates = payload["updates"]
    optimizer.load_state_dict(payload["optimizer"])
    if scaler is not None and payload["scaler"] is not None:
        scaler.load_state_dict(payload["scaler"])
    if min(payload["history"]["losses"]) != payload["best_loss"]:
        raise ValueError("Saved best training loss does not match loss history")
    rank = dist.get_rank() if dist.is_initialized() else 0
    if rank < len(payload["rng_states"]):
        _restore_rng(payload["rng_states"][rank], device)
    else:
        new_seed = settings["seed"] + payload["epoch"] * 1000 + rank
        random.seed(new_seed)
        np.random.seed(new_seed)
        torch.manual_seed(new_seed)
    return payload["history"]
