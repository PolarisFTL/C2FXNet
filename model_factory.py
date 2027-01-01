"""Model construction and strict loading of C2FXNet checkpoints."""

from pathlib import Path

import torch

import config
from nets.yolo_text import YoloBody


def _state_dict(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    state = state.get("state_dict", state)
    if not state or not all(isinstance(t, torch.Tensor) for t in state.values()):
        raise ValueError("Expected model weights. For training state, use train --resume.")
    if all(key.startswith("module.") for key in state):
        state = {key[7:]: value for key, value in state.items()}
    return state


def build_model(
    anchors_mask,
    num_classes,
    *,
    pretrained=False,
    device=None,
    minilm_dir=None,
    backbone_weights=None,
    image_only=False,
):
    text_dir = Path(minilm_dir or config.minilm_dir)
    if not image_only and not (text_dir / "config.json").is_file():
        raise FileNotFoundError(f"Missing MiniLM at {text_dir}. Specify --minilm-dir.")
    model = YoloBody(
        anchors_mask,
        num_classes,
        pretrained=False,
        topk=config.topk,
        num_expert_groups=config.num_expert_groups,
        feat_dim=64,
        use_film=True,
        text_backend=None if image_only else "hf",
        hf_model_name=str(text_dir),
    )
    if pretrained:
        if not backbone_weights:
            raise ValueError("Pass backbone_weights to initialize the backbone.")
        model.backbone.load_state_dict(_state_dict(backbone_weights), strict=True)
    return model.to(device) if device is not None else model


def load_checkpoint(model, path):
    state = _state_dict(path)
    prototypes = state.get("scene_text_matrix")
    if (
        prototypes is None
        or prototypes.shape != (3, 64)
        or not torch.isfinite(prototypes).all()
        or (prototypes.norm(dim=1) == 0).any()
    ):
        raise ValueError("Expected three valid scene prototypes in the checkpoint.")
    if model.text_encoder is None:
        # Image inference uses the stored prototypes. Validate all detector tensors.
        state = {
            k: v for k, v in state.items() if not k.startswith(("text_encoder.", "text_projector."))
        }
        model.scene_text_matrix = next(model.parameters()).new_empty((3, 64))
    model.load_state_dict(state, strict=True)
    return len(state)


def load_detector(weights, device, minilm_dir=None):
    """Optionally validate the complete training model before discarding its text tower."""
    model = build_model(
        config.anchors_mask,
        config.num_classes,
        minilm_dir=minilm_dir,
        image_only=minilm_dir is None,
    )
    loaded = load_checkpoint(model, weights)
    model.text_encoder = None
    model.text_projector = None
    model.text_backend = None
    return model.eval().to(device), loaded
