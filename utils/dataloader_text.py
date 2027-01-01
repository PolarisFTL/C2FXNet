"""Training images, YOLO targets, scene labels and object descriptions."""

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class YoloJsonlDataset(Dataset):
    scene_ids = {"fog": 0, "dark": 1, "normal": 2}

    def __init__(self, manifest, input_shape, num_classes):
        self.manifest = Path(manifest)
        with self.manifest.open(encoding="utf-8-sig") as stream:
            self.rows = [(i, s) for i, s in enumerate(stream, 1) if s.strip()]
        self.input_shape = input_shape
        self.num_classes = num_classes

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        line_no, row = self.rows[index]
        record = json.loads(row)
        scene = record["scene"]
        if scene not in self.scene_ids:
            raise ValueError(f"{self.manifest}:{line_no}: unknown scene {scene!r}")
        path = self.manifest.parent / record["image"]
        with Image.open(path) as image:
            image = image.convert("RGB")

        # Fine text describes the entire source image, pooled across its objects.
        boxes, prompts = [], []
        for obj in record["objects"]:
            x1, y1, x2, y2 = obj["bbox"]
            class_id = obj["class_id"]
            if not (0 <= class_id < self.num_classes and x1 < x2 and y1 < y2):
                raise ValueError(f"{self.manifest}:{line_no}: invalid class or box")
            descriptions = obj["prompts"]
            if not isinstance(descriptions, list) or not all(
                isinstance(s, str) for s in descriptions
            ):
                raise ValueError(f"{self.manifest}:{line_no}: expected a list of prompt strings")
            boxes.append([x1, y1, x2, y2, class_id])
            prompts.extend(descriptions)

        boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 5)
        pixels, boxes = self._augment(image, boxes)
        pixels = pixels.astype(np.float32) / 255.0

        # Each target is (batch index, class, cx, cy, w, h) in normalized units.
        targets = np.zeros((len(boxes), 6), dtype=np.float32)
        height, width = self.input_shape
        boxes[:, [0, 2]] /= width
        boxes[:, [1, 3]] /= height
        boxes[:, 2:4] -= boxes[:, :2]
        boxes[:, :2] += boxes[:, 2:4] / 2
        targets[:, 1] = boxes[:, 4]
        targets[:, 2:] = boxes[:, :4]
        return pixels.transpose(2, 0, 1), targets, self.scene_ids[scene], prompts

    @staticmethod
    def _rand(a=0.0, b=1.0):
        return np.random.rand() * (b - a) + a

    def _augment(self, image, boxes, jitter=0.3, hue=0.1, sat=0.7, val=0.4):
        iw, ih = image.size
        h, w = self.input_shape
        aspect = iw / ih * self._rand(1 - jitter, 1 + jitter) / self._rand(1 - jitter, 1 + jitter)
        scale = self._rand(0.25, 2)
        if aspect < 1:
            nh = int(scale * h)
            nw = max(1, int(nh * aspect))
        else:
            nw = int(scale * w)
            nh = max(1, int(nw / aspect))

        image = image.resize((nw, nh), Image.Resampling.BICUBIC)
        dx = int(self._rand(0, w - nw))
        dy = int(self._rand(0, h - nh))
        canvas = Image.new("RGB", (w, h), (128, 128, 128))
        canvas.paste(image, (dx, dy))
        flip = self._rand() < 0.5
        if flip:
            canvas = canvas.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

        # Apply a separate lookup table for each HSV channel.
        gains = np.random.uniform(-1, 1, 3) * [hue, sat, val] + 1
        channels = cv2.split(cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2HSV))
        x = np.arange(256, dtype=gains.dtype)
        tables = [
            ((x * gains[0]) % 180).astype(np.uint8),
            np.clip(x * gains[1], 0, 255).astype(np.uint8),
            np.clip(x * gains[2], 0, 255).astype(np.uint8),
        ]
        hsv = cv2.merge([cv2.LUT(ch, table) for ch, table in zip(channels, tables)])
        pixels = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

        boxes[:, [0, 2]] = boxes[:, [0, 2]] * nw / iw + dx
        boxes[:, [1, 3]] = boxes[:, [1, 3]] * nh / ih + dy
        if flip:
            boxes[:, [0, 2]] = w - boxes[:, [2, 0]]
        boxes[:, :2] = np.maximum(boxes[:, :2], 0)
        boxes[:, 2:4] = np.minimum(boxes[:, 2:4], [w, h])
        keep = (boxes[:, 2] - boxes[:, 0] > 1) & (boxes[:, 3] - boxes[:, 1] > 1)
        return pixels, boxes[keep]


def yolo_dataset_collate(batch):
    images, boxes, scene_ids, prompts = zip(*batch)
    for i, targets in enumerate(boxes):
        targets[:, 0] = i
    return (
        torch.from_numpy(np.stack(images)),
        torch.from_numpy(np.concatenate(boxes, axis=0)),
        torch.tensor(scene_ids, dtype=torch.long),
        list(prompts),
    )
