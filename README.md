### 📖 C2FXNet: Coarse-to-Fine Scene Expert for Unified Object Detection across Adverse Weather

[![Paper](https://img.shields.io/badge/Paper-ACM%20MM%202026-2674BD)](https://doi.org/10.1145/3767308.3834979)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1.2-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)

**[Tianle Fang](https://polarisftl.github.io/)**<sup>1</sup>, Zhenbing Liu<sup>2</sup>, Chong Yin<sup>3</sup>, Bolun Li<sup>2</sup>, Haoxiang Lu<sup>2</sup><br>
<sup>1</sup> Jilin University &ensp; <sup>2</sup> Guilin University of Electronic Technology &ensp; <sup>3</sup> Hainan University

---

C2FXNet uses one detector for foggy, dark and clear scenes. The Multi-step Reasoning Router (MRR) reads three feature scales with a GRU. Fine Scene Refinement (FSR) uses object descriptions during training. The Scene-aware Mixture-of-Experts (SMoE) combines the expert features using the selected scene.

#### 📊 Results from the paper

The [ACM MM 2026 paper](https://doi.org/10.1145/3767308.3834979) reports 63.70% mAP on RTTS, 71.14% on ExDark and 54.19% on AWD.

[![Table 2. Comparison with other detectors on RTTS, ExDark and AWD](figs/table2.png)](figs/table2.png)

[![Table 4. Ablation study of the router, fine scene refinement, text encoders and expert groups](figs/table4.png)](figs/table4.png)

#### 📢 News

- **ACM MM 2026** · C2FXNet was accepted at the 34th ACM International Conference on Multimedia.
- The C2FXNet training and evaluation code is available. Both commands use prepared annotations. Data preparation tools and model weights will follow separately.

#### 🔧 Requirements and Installation

We use Python 3.10, PyTorch 2.1.2 and torchvision 0.16.2. Run the following commands from the repository root in a clean Python environment.

```bash
python -m pip install -r requirements.txt
python main.py --help
```

For GPU training, install the matching PyTorch and torchvision builds for your CUDA environment. Training uses a local copy of [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). Point `--minilm-dir` to a directory containing its configuration, tokenizer and model weights. The encoder is frozen. Image-only evaluation uses the scene prototypes stored in the detector checkpoint.

#### 🚗 Datasets

| Dataset | Google Drive | BaiduYun |
| --- | --- | --- |
| AWD | | |
| RTTS | | |
| ExDark | | |

#### 📦 Weights

| Model | Google Drive | BaiduYun |
| --- | --- | --- |
| YOLOv7-Tiny backbone | | |
| C2FXNet | | |

#### 📝 Input format

Use one JSON object per line for training. The example below illustrates the format with a single object. Paths are absolute or relative to the manifest. Coordinates are pixel values in the original image, ordered as `[xmin, ymin, xmax, ymax]`.

```json
{"image":"images/fog/0001.jpg","scene":"fog","objects":[{"bbox":[24,40,155,210],"class_id":0,"prompts":["A person in a blue jacket walking through fog."]}]}
```

- Scene names are `fog`, `dark` and `normal` (clear).
- Class IDs follow [classes.txt](model_data/classes.txt) in order, starting at zero. They represent person, bicycle, car, motorbike and bus.
- Supply the object descriptions directly in `prompts`. The training script consumes these strings without running a caption generator. It pools all descriptions from the source image before spatial augmentation.

Validation and testing use the same plain-text format. Each line contains an image path and zero or more space-separated boxes in `xmin,ymin,xmax,ymax,class_id[,difficult]` format. Use a final `1` to mark a difficult object. Keep images without target objects as path-only lines. Use paths without whitespace and unique image stems within each split.

```text
images/0001.jpg 24,40,155,210,0 215,80,330,146,2
images/0002.png 44,31,75,92,1,1
images/0003.jpg
```

#### 🚀 Training

All example paths below are placeholders for your local files. The backbone file must contain a YOLOv7-Tiny backbone state dictionary.

```bash
python main.py train --train-jsonl data/train.jsonl \
    --minilm-dir model_data/all-MiniLM-L6-v2 \
    --backbone weights/yolov7_tiny_backbone_weights.pth \
    --val data/rtts.txt data/exdark.txt \
    --batch-size 16 --epochs 100 --out runs/c2fxnet
```

The detector uses 640 × 640 input images. The default optimizer is SGD with an initial learning rate of 0.01, momentum of 0.937 and weight decay of 0.0005. With a pretrained backbone, the default schedule freezes the backbone for the first 30 epochs. To train with a randomly initialized backbone, omit `--backbone` and set `--freeze-epochs 0`. Omit `--val` to train without periodic evaluation.

Use `torchrun` for multi-GPU training on Linux with NCCL. The batch size is global and must be divisible by the number of GPUs.

```bash
torchrun --standalone --nproc_per_node=2 main.py train \
    --train-jsonl data/train.jsonl --minilm-dir model_data/all-MiniLM-L6-v2 \
    --backbone weights/yolov7_tiny_backbone_weights.pth \
    --batch-size 16 --epochs 100 --out runs/c2fxnet_ddp
```

Resume a run using its training state. Keep the original training settings and output directory.

```bash
python main.py train --train-jsonl data/train.jsonl \
    --minilm-dir model_data/all-MiniLM-L6-v2 --val data/rtts.txt data/exdark.txt \
    --resume runs/c2fxnet/resume_last.pth --out runs/c2fxnet
```

Training writes one line per epoch to `metrics.jsonl`. Validation runs every five epochs and at the end of training when `--val` is set. Periodic EMA snapshots accompany these files.

| Filename | Purpose |
| --- | --- |
| `last_epoch_weights.pth` | Latest EMA detector for evaluation |
| `best_epoch_weights.pth` | EMA from the epoch with the lowest training loss |
| `resume_last.pth` | Training state for resuming at an epoch boundary |

#### 🔥 Evaluation

```bash
python main.py test --weights runs/c2fxnet/last_epoch_weights.pth \
    --val data/rtts.txt data/exdark.txt data/awd.txt \
    --batch-size 16 --out runs/eval
```

Use a different manifest filename for each split. The command evaluates the same EMA weights on each split. Each output JSON contains the image count, per-class AP, mAP and the checkpoint checksum. Metrics use continuous VOC AP at IoU 0.50 in percent, with a confidence threshold of 0.001 and class-wise NMS at IoU 0.50. The test command needs only images and detection annotations. To load and validate the full checkpoint including the text tower, pass `--minilm-dir` with the same local encoder used during training.

#### 🔗 Citation

If you find this work useful, please consider citing our paper.

```bibtex
@inproceedings{fang2026c2fxnet,
  title     = {{C2FXNet}: Coarse-to-Fine Scene Expert for Unified Object Detection across Adverse Weather},
  author    = {Fang, Tianle and Liu, Zhenbing and Yin, Chong and Li, Bolun and Lu, Haoxiang},
  booktitle = {Proceedings of the 34th ACM International Conference on Multimedia},
  year      = {2026},
  doi       = {10.1145/3767308.3834979}
}
```

#### 🌻 Acknowledgements

We thank the authors of [YOLOv7-Tiny PyTorch](https://github.com/bubbliiiing/yolov7-tiny-pytorch) and [Sentence Transformers](https://github.com/UKPLab/sentence-transformers). The detector, training loss and bounding box utilities adapt YOLOv7-Tiny components for scene routing and text-guided training. The [upstream license](LICENSES/YOLOv7-Tiny-GPL-3.0.txt) is included with this source distribution.
