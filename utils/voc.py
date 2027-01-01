"""Independent VOC AP50 scorer for C2FXNet text files. All AP values are percentages.

score(gt, dr) accepts two folders or two mappings keyed by the same image IDs.
Values can be text or iterables of lines. Keep an empty entry for each image
without detections. Ground truth lines are 'name x1 y1 x2 y2 [difficult]'.
Predictions are 'name confidence x1 y1 x2 y2' with no additional score cut.
"""

from collections import Counter, defaultdict
from collections.abc import Mapping
from pathlib import Path

import numpy as np


def _read(src):
    if isinstance(src, Mapping):
        return src
    return {p.stem: p.read_text(encoding="utf-8-sig") for p in Path(src).glob("*.txt")}


def _parse(value, prediction):
    if isinstance(value, bytes):
        value = value.decode("utf-8-sig")
    lines = value.splitlines() if isinstance(value, str) else value
    for line in lines:
        fields = line.split()
        if not fields:
            continue
        difficult = not prediction and fields[-1] == "difficult"
        if difficult:
            fields.pop()
        n = 5 if prediction else 4
        if len(fields) <= n:
            raise ValueError("Incomplete line: " + repr(line))
        label = " ".join(fields[:-n])
        yield label, float(fields[-5]) if prediction else difficult, tuple(map(float, fields[-4:]))


def _iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0]) + 1
    h = min(a[3], b[3]) - max(a[1], b[1]) + 1
    if w <= 0 or h <= 0:
        return 0.0
    area_a = (a[2] - a[0] + 1) * (a[3] - a[1] + 1)
    area_b = (b[2] - b[0] + 1) * (b[3] - b[1] + 1)
    return w * h / (area_a + area_b - w * h)


def score(gt, dr):
    """Match within each image, then integrate a global PR curve per class."""
    gt, dr = _read(gt), _read(dr)
    if set(gt) != set(dr):
        raise ValueError(
            "Mismatched IDs: %d missing DR, %d missing GT"
            % (len(set(gt) - set(dr)), len(set(dr) - set(gt)))
        )
    positives, difficult_counts = Counter(), Counter()
    ranks, ignored, detections = defaultdict(list), Counter(), Counter()
    # Legacy file glob is sorted including the .txt extension, then confidence
    # is sorted stably. The tie order matters for four-decimal confidences.
    for image_id in sorted(gt, key=lambda k: str(k) + ".txt"):
        targets, used = defaultdict(list), set()
        for name, difficult, box in _parse(gt[image_id], False):
            targets[name].append((box, difficult))
            (difficult_counts if difficult else positives)[name] += 1
        for name, conf, box in sorted(_parse(dr[image_id], True), key=lambda row: -row[1]):
            detections[name] += 1
            best, idx = 0.0, None
            for i, (ref, _) in enumerate(targets[name]):
                overlap = _iou(box, ref)
                if overlap > best:
                    best, idx = overlap, i
            tp = False
            if best >= 0.5:
                if targets[name][idx][1]:
                    ignored[name] += 1
                    continue
                if (name, idx) not in used:
                    used.add((name, idx))
                    tp = True
            ranks[name].append((conf, tp))
    if not positives:
        raise ValueError("No non-difficult objects found")
    aps, counts = {}, {}
    for name in sorted(positives):
        rows = ranks[name]
        rows.sort(key=lambda row: -row[0])
        hits = np.fromiter((r[1] for r in rows), dtype=np.bool_, count=len(rows))
        cumulative = np.cumsum(hits)
        precision = cumulative / np.arange(1, len(rows) + 1)
        envelope = np.maximum.accumulate(precision[::-1])[::-1]
        # Recall advances by 1/N per TP, so only these precisions contribute.
        aps[name] = float(envelope[hits].sum() * 100 / positives[name])
        tp = int(hits.sum())
        counts[name] = dict(
            gt=positives[name],
            difficult=difficult_counts[name],
            detections=detections[name],
            ignored=ignored[name],
            tp=tp,
            fp=len(rows) - tp,
        )
    return dict(
        images=len(gt),
        mAP50=sum(aps.values()) / len(aps),
        AP50=aps,
        counts=counts,
        unscored_detections={k: v for k, v in detections.items() if k not in positives},
    )
