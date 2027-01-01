"""C2FXNet training on a single device or with torchrun."""

import json
import os
from datetime import timedelta
from functools import partial

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

import config as cfg
from evaluate import validate
from model_factory import build_model
from nets.yolo_training import ModelEMA, YOLOLoss, get_lr_scheduler, set_optimizer_lr
from utils.dataloader_text import YoloJsonlDataset, yolo_dataset_collate
from utils.resume_state import read_resume, restore_resume, save_resume
from utils.utils import get_anchors, get_classes, seed_everything, worker_init_fn
from utils.utils_fit_text import fit_one_epoch


def make_optimizer(model, batch_size, epochs):
    # Build both groups before freezing so unfreezing retains momentum.
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if param.requires_grad:
            group = no_decay if param.ndim < 2 or name.endswith(".h0") else decay
            group.append(param)
    groups = [
        {"params": no_decay, "weight_decay": 0.0},
        {"params": decay, "weight_decay": cfg.weight_decay},
    ]
    low, high = (3e-4, 1e-3) if cfg.optimizer_type == "adam" else (5e-4, 5e-2)
    lr = min(max(batch_size / 16 * cfg.Init_lr, low), high)
    min_lr = min(max(batch_size / 16 * cfg.Min_lr, low * 0.01), high * 0.01)
    if cfg.optimizer_type == "sgd":
        optimizer = torch.optim.SGD(groups, lr, momentum=cfg.momentum, nesterov=True)
    elif cfg.optimizer_type == "adam":
        optimizer = torch.optim.Adam(groups, lr, betas=(cfg.momentum, 0.999))
    else:
        raise ValueError(f"Unknown optimizer: {cfg.optimizer_type}")
    return optimizer, get_lr_scheduler(cfg.lr_decay_type, lr, min_lr, epochs)


def train(args, device, rank, world):
    if args.epochs < 1 or args.freeze_epochs < 0:
        raise ValueError("Use positive epochs and a nonnegative number of frozen epochs")
    if args.batch_size % world:
        raise ValueError("Global batch size must be divisible by the number of GPUs")
    if len({path.stem for path in args.val}) != len(args.val):
        raise ValueError("Give each validation manifest a unique file stem")
    for path in args.val:
        if not path.is_file():
            raise FileNotFoundError(path)
    _, num_classes = get_classes(cfg.classes_path)
    anchors, _ = get_anchors(cfg.anchors_path)
    dataset = YoloJsonlDataset(args.train_jsonl, cfg.input_shape, num_classes)
    steps = len(dataset) // args.batch_size
    if steps == 0:
        raise ValueError("Training set smaller than the global batch")
    saved = read_resume(args.resume) if args.resume else None
    start = saved["epoch"] if saved else 0
    if start >= args.epochs:
        if rank == 0:
            print(f"Checkpoint already completed {start} epochs")
        return
    freeze_epochs = args.freeze_epochs if args.backbone_weights else 0
    if saved:
        previous = saved["settings"]
        freeze_epochs = previous["freeze_epoch"] if previous["freeze_train"] else 0
    settings = dict(
        freeze_train=freeze_epochs > 0,
        freeze_epoch=freeze_epochs,
        freeze_batch=args.batch_size,
        unfreeze_batch=args.batch_size,
        optimizer_type=cfg.optimizer_type,
        train_size=len(dataset),
        epochs=args.epochs,
        seed=cfg.seed,
    )

    model = build_model(
        cfg.anchors_mask,
        num_classes,
        pretrained=args.backbone_weights is not None and saved is None,
        device=device,
        minilm_dir=args.minilm_dir,
        backbone_weights=args.backbone_weights,
    ).train()
    if world > 1:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    optimizer, scheduler = make_optimizer(model, args.batch_size, args.epochs)
    criterion = YOLOLoss(anchors, num_classes, cfg.input_shape, cfg.anchors_mask)
    scaler = None
    if device.type == "cuda" and not args.no_amp:
        scaler = torch.cuda.amp.GradScaler(init_scale=1024.0)
    ema = ModelEMA(model)
    history = {"losses": [], "scene_loss": [], "route_loss": []}
    if saved:
        history = restore_resume(
            saved,
            model=model,
            ema=ema,
            optimizer=optimizer,
            scaler=scaler,
            settings=settings,
            device=device,
        )
        del saved

    sampler = DistributedSampler(dataset, shuffle=True) if world > 1 else None
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size // world,
        num_workers=args.workers,
        shuffle=sampler is None,
        sampler=sampler,
        pin_memory=device.type == "cuda",
        drop_last=True,
        collate_fn=yolo_dataset_collate,
        worker_init_fn=partial(worker_init_fn, rank=rank, seed=cfg.seed),
    )

    def wrap():
        if world == 1:
            return model
        return DistributedDataParallel(
            model,
            device_ids=[device.index],
            find_unused_parameters=True,
            gradient_as_bucket_view=True,
        )

    frozen = start < freeze_epochs
    if frozen:
        model.backbone.requires_grad_(False)
    network = wrap()
    if rank == 0:
        args.out.mkdir(parents=True, exist_ok=True)
        print(
            f"{len(dataset)} images, {steps} steps/epoch, global batch {args.batch_size}, "
            f"{world} process(es), first epoch {start + 1}, frozen epochs {freeze_epochs}"
        )
    for index in range(start, args.epochs):
        epoch = index + 1
        if frozen and index >= freeze_epochs:
            # DDP registers its gradient hooks for the parameters trainable at construction.
            del network
            model.backbone.requires_grad_(True)
            network = wrap()
            frozen = False
        if sampler is not None:
            sampler.set_epoch(index)
        set_optimizer_lr(optimizer, scheduler, index)
        stats = fit_one_epoch(
            network, ema, criterion, optimizer, scaler, loader, device, epoch, args.epochs, steps
        )
        history["losses"].append(stats["loss"])
        history["scene_loss"].append(stats["scene"])
        history["route_loss"].append(stats["regularizer"])
        if rank == 0:
            report = dict(epoch=epoch, lr=optimizer.param_groups[0]["lr"], **stats)
            weights = ema.ema.state_dict()
            if epoch % cfg.save_period == 0 or epoch == args.epochs:
                torch.save(weights, args.out / f"ep{epoch:03d}-loss{stats['loss']:.3f}.pth")
            if stats["loss"] <= min(history["losses"]):
                torch.save(weights, args.out / "best_epoch_weights.pth")
            torch.save(weights, args.out / "last_epoch_weights.pth")
            if args.val and (epoch % cfg.eval_period == 0 or epoch == args.epochs):
                report["validation"] = {}
                for path in args.val:
                    result = validate(
                        ema.ema, path, device, batch_size=args.batch_size, workers=args.workers
                    )
                    report["validation"][path.stem] = result["mAP50"]
            line = json.dumps(report)
            print(line, flush=True)
            with (args.out / "metrics.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(line + "\n")
        save_resume(
            args.out / "resume_last.pth",
            epoch=epoch,
            model=model,
            ema=ema,
            optimizer=optimizer,
            scaler=scaler,
            history=history,
            settings=settings,
            device=device,
        )
        if world > 1:
            dist.barrier()


def main(args):
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("C2FX_CACHE_FINE", "1")
    seed_everything(cfg.seed)
    world = int(os.environ.get("WORLD_SIZE", "1"))
    device = torch.device(args.device)
    if world > 1:
        if device.type != "cuda":
            raise ValueError("Distributed training requires CUDA")
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
        dist.init_process_group("nccl", timeout=timedelta(minutes=45))
    try:
        train(args, device, dist.get_rank() if world > 1 else 0, world)
    finally:
        if world > 1:
            dist.destroy_process_group()
