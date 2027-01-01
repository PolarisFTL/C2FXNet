"""Shared image-only validation and testing with VOC AP at IoU 0.5."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

import config
from model_factory import load_detector
from utils.utils_bbox import DecodeBox
from utils.voc import score


CONFIDENCE = 0.001
NMS_IOU = 0.5
CLASS_NAMES = config.classes_path.read_text(encoding="utf-8").splitlines()


class EvaluationSet(Dataset):
    """One image path plus zero or more x1,y1,x2,y2,class_id[,difficult] boxes."""

    def __init__(self, manifest):
        manifest = Path(manifest)
        self.paths, self.gt = [], {}
        for line_no, line in enumerate(manifest.read_text(encoding="utf-8-sig").splitlines(), 1):
            if not line.strip():
                continue
            file, *boxes = line.split()
            path = manifest.parent / file
            key = path.stem
            if key in self.gt:
                raise ValueError(f"{manifest}:{line_no}: duplicate image ID {key}")
            targets = []
            for entry in boxes:
                x1, y1, x2, y2, label, *flag = map(int, entry.split(","))
                if (
                    not 0 <= label < len(CLASS_NAMES)
                    or flag not in ([], [0], [1])
                    or x2 < x1
                    or y2 < y1
                ):
                    raise ValueError(f"{manifest}:{line_no}: invalid target {entry}")
                suffix = " difficult" if flag == [1] else ""
                targets.append(f"{CLASS_NAMES[label]} {x1} {y1} {x2} {y2}{suffix}")
            self.paths.append(path)
            self.gt[key] = targets
        if not self.paths:
            raise ValueError(f"Empty evaluation manifest: {manifest}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        height, width = config.input_shape
        with Image.open(path) as image:
            image = image.convert("RGB")
            w, h = image.size
            scale = min(width / w, height / h)
            nw, nh = int(w * scale), int(h * scale)
            resized = image.resize((nw, nh), Image.Resampling.BICUBIC)
            canvas = Image.new("RGB", (width, height), (128, 128, 128))
            canvas.paste(resized, ((width - nw) // 2, (height - nh) // 2))
        return path.stem, (h, w), np.asarray(canvas, dtype=np.float32)


def collate_images(items):
    keys, sizes, images = zip(*items)
    inputs = np.stack(images)
    inputs /= 255.0
    return keys, sizes, torch.from_numpy(inputs.transpose(0, 3, 1, 2))


@torch.inference_mode()
def validate(model, manifest, device, batch_size=16, workers=4):
    """Evaluate an EMA model or a standalone detector. All AP values are percentages."""
    dataset = EvaluationSet(manifest)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=workers,
        collate_fn=collate_images,
        shuffle=False,
    )
    anchors = np.loadtxt(config.anchors_path, delimiter=",").reshape(-1, 2)
    decoder = DecodeBox(anchors, len(CLASS_NAMES), config.input_shape, config.anchors_mask)
    was_training = model.training
    model.eval()
    predictions = {}
    try:
        for keys, sizes, batch in tqdm(loader, desc=Path(manifest).stem, mininterval=5):
            heads = model(batch.to(device), return_aux=False)
            decoded = torch.cat(decoder.decode_box(heads), dim=1)
            for index, (key, size) in enumerate(zip(keys, sizes)):
                boxes = decoder.non_max_suppression(
                    decoded[index : index + 1],
                    len(CLASS_NAMES),
                    config.input_shape,
                    np.array(size),
                    True,
                    conf_thres=CONFIDENCE,
                    nms_thres=NMS_IOU,
                )[0]
                # Preserve the VOC text export's confidence precision and integer coordinates.
                predictions[key] = (
                    []
                    if boxes is None
                    else [
                        f"{CLASS_NAMES[int(label)]} {str(obj * cls)[:6]} "
                        f"{int(left)} {int(top)} {int(right)} {int(bottom)}"
                        for top, left, bottom, right, obj, cls, label in boxes
                    ]
                )
    finally:
        model.train(was_training)
    result = score(dataset.gt, predictions)
    result.update(confidence=CONFIDENCE, nms_iou=NMS_IOU)
    return result


def main(args):
    device = torch.device(args.device)
    model, loaded = load_detector(args.weights, device, args.minilm_dir)
    checksum = hashlib.sha256(args.weights.read_bytes()).hexdigest()
    print(f"Loaded {loaded} tensors. SHA-256 {checksum}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    if len({p.stem for p in args.val}) != len(args.val):
        raise ValueError("Give each evaluation manifest a unique file stem.")
    for path in args.val:
        result = validate(model, path, device, args.batch_size, args.workers)
        result.update(
            weights_sha256=checksum,
            loaded_keys=loaded,
            manifest_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )
        output = args.out / (path.stem + ".json")
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"{path.stem}: {result['images']} images, mAP50 = {result['mAP50']:.4f}%")
        print(json.dumps(result["AP50"]), flush=True)
