"""Joint detection, scene classification and routing optimization."""

import torch
import torch.distributed as dist
import torch.nn.functional as F
from tqdm import tqdm


def fit_one_epoch(model, ema, criterion, optimizer, scaler, loader, device, epoch, epochs, steps):
    model.train()
    primary = not dist.is_initialized() or dist.get_rank() == 0
    totals = torch.zeros(8, device=device, dtype=torch.float64)
    with tqdm(total=steps, desc=f"Epoch {epoch}/{epochs}", disable=not primary) as progress:
        for step, (images, targets, scenes, prompts) in enumerate(loader):
            if step >= steps:
                break
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            scenes = scenes.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=scaler is not None):
                heads, logits, routes, auxiliary, *_ = model(images, prompts)
                # Keep matching and box losses in FP32 even when the model uses AMP.
                with torch.cuda.amp.autocast(enabled=False):
                    detection = criterion([head.float() for head in heads], targets, images)
                scene = F.cross_entropy(logits, scenes)
                regularizer = 0.05 * auxiliary
                loss = detection + 0.1 * scene + regularizer

            if scaler is None:
                loss.backward()
                optimizer.step()
                ema.update(model)
            else:
                scaler.scale(loss).backward()
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= old_scale:
                    ema.update(model)

            with torch.no_grad():
                accuracy = (logits.argmax(dim=1) == scenes).float().mean() * 100
                stats = torch.stack(
                    [
                        loss.squeeze(),
                        detection.squeeze(),
                        scene,
                        regularizer,
                        accuracy,
                        *routes.float().mean(dim=0),
                    ]
                ).float()
                if dist.is_initialized():
                    dist.all_reduce(stats)
                    stats /= dist.get_world_size()
                totals += stats
                if primary and (step % 10 == 0 or step + 1 == steps):
                    progress.set_postfix(loss=f"{totals[0].item() / (step + 1):.4f}")
                progress.update()

    names = ("loss", "detection", "scene", "regularizer", "accuracy", "fog", "dark", "normal")
    return dict(zip(names, (totals / steps).tolist()))
