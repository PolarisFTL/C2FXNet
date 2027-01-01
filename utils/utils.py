"""Input metadata and training seeds."""

import random

import numpy as np
import torch


def get_classes(classes_path):
    names = classes_path.read_text(encoding="utf-8-sig").splitlines()
    return names, len(names)


def get_anchors(anchors_path):
    anchors = np.loadtxt(anchors_path, delimiter=",").reshape(-1, 2)
    return anchors, len(anchors)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def worker_init_fn(worker_id, rank, seed):
    # Use one augmentation seed per rank to preserve the training protocol.
    worker_seed = seed + rank
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    torch.manual_seed(worker_seed)
