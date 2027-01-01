"""C2FXNet detector and training defaults."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
classes_path = ROOT / "model_data/classes.txt"
anchors_path = ROOT / "model_data/yolo_anchors.txt"
anchors_mask = [[6, 7, 8], [3, 4, 5], [0, 1, 2]]
num_classes = 5
input_shape = [640, 640]
topk = 1
num_expert_groups = 1
minilm_dir = ROOT / "model_data/all-MiniLM-L6-v2"

seed = 11
optimizer_type = "sgd"
momentum = 0.937
weight_decay = 5e-4
lr_decay_type = "cos"
Init_lr = 0.01
Min_lr = Init_lr * 0.02
eval_period = 5
save_period = 5
Freeze_Epoch = 30
UnFreeze_Epoch = 100
Unfreeze_batch_size = 16
num_workers = 4
