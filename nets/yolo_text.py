"""C2FXNet with a three-step GRU router and scene-conditioned experts."""

import os
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import Backbone, Conv, Multi_Concat_Block
from .Common import FAFE, LLFR, TripletAttention


def freeze_module(m: nn.Module):
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


DEFAULT_COARSE_PROMPTS: Dict[str, List[str]] = {
    "fog": ["fog scene"],
    "dark": ["dark scene"],
    "normal": ["clear scene"],
}


class FrozenHFTextEncoder(nn.Module):
    """Pool MiniLM tokens over the non-padding positions of each prompt."""

    def __init__(self, model_name: str, device=None):
        super().__init__()
        try:
            from transformers import AutoModel, AutoTokenizer
        except ImportError as e:
            raise ImportError(
                "Transformers not installed. Please `pip install transformers`"
            ) from e

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        self.model = AutoModel.from_pretrained(model_name, local_files_only=True)
        freeze_module(self.model)

        self.device = device
        if device is not None:
            self.model.to(device)

    @torch.no_grad()
    def encode(self, texts: List[str]) -> torch.Tensor:
        if len(texts) == 0:
            raise ValueError("texts list is empty.")
        enc = self.tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
        model_device = next(self.model.parameters()).device
        enc = {k: v.to(model_device) for k, v in enc.items()}

        out = self.model(**enc)
        mask = enc["attention_mask"].unsqueeze(-1)
        last = out.last_hidden_state.float()
        return F.normalize((last * mask).sum(1) / mask.sum(1).clamp_min(1), dim=-1)


class TextProjector(nn.Module):
    """Project both coarse and fine prompts into the routing space."""

    def __init__(self, txt_dim: int, feat_dim: int = 64):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(txt_dim, 256), nn.ReLU(inplace=True), nn.Linear(256, feat_dim)
        )

    @torch.no_grad()
    def build_scene_prototypes(self, bank_dict: Dict[str, List[torch.Tensor]], device=None):
        order = ["fog", "dark", "normal"]
        vecs = []
        for k in order:
            if k not in bank_dict or len(bank_dict[k]) == 0:
                raise ValueError(f"bank_dict['{k}'] is missing or empty.")
            t = torch.stack(bank_dict[k], dim=0)
            if device is not None:
                t = t.to(device)
            t = F.normalize(self.proj(t).mean(dim=0), dim=-1)
            vecs.append(t)
        W = torch.stack(vecs, dim=0)
        return W, order


class SceneRouter(nn.Module):
    """Compute the joint visual descriptor and normalized scene weights."""

    def __init__(self, num_scenes=3, num_experts=3, topk=1, feat_dim=64, tau=1.0):
        super().__init__()
        self.fusion_conv = nn.Sequential(
            Conv(896, 256, 1), Conv(256, 128, 3), Conv(128, feat_dim, 1)
        )
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.tau = tau
        self.topk = topk
        self.num_experts = num_experts
        self.fallback_classifier = nn.Linear(feat_dim, num_scenes)

    def visual_descriptor(self, features):
        target_hw = features[0].shape[-2:]
        fused = [
            F.interpolate(f, size=target_hw, mode="nearest") if f.shape[-2:] != target_hw else f
            for f in features
        ]
        fused = torch.cat(fused, dim=1)
        x = self.fusion_conv(fused)
        x = self.gap(x).flatten(1)
        return x

    def forward(self, features, scene_text_matrix=None):
        x = self.visual_descriptor(features)
        x_n = F.normalize(x, dim=-1)

        if isinstance(scene_text_matrix, torch.Tensor) and scene_text_matrix.numel() > 0:
            W = F.normalize(scene_text_matrix, dim=-1)
            cls_logits = (x_n @ W.t()) / self.tau
            gate_logits = cls_logits
        else:
            cls_logits = self.fallback_classifier(x)
            gate_logits = cls_logits

        probs = F.softmax(gate_logits.float(), dim=-1)
        if self.topk >= probs.size(1):
            topk_mask = torch.ones_like(probs)
            route_weights = probs
        else:
            topk = torch.topk(probs, k=self.topk, dim=-1)
            topk_mask = torch.zeros_like(probs)
            topk_mask.scatter_(1, topk.indices, 1.0)
            route_weights = probs * topk_mask
            route_weights = route_weights / (route_weights.sum(dim=-1, keepdim=True) + 1e-9)

        # Average the routed load across workers and retain the local gradient.
        me = route_weights.mean(dim=0)
        if self.training and torch.distributed.is_initialized():
            joint = me.detach().clone()
            torch.distributed.all_reduce(joint)
            me = me + (joint / torch.distributed.get_world_size() - me).detach()
        aux_loss = probs.size(1) * torch.sum(me * me)

        return route_weights, cls_logits, aux_loss, topk_mask.bool(), gate_logits, x


class ScaleProjection(nn.Module):
    """Apply the columns of the fusion kernel associated with one scale."""

    profile_functional_linear = True

    def forward(self, x, weight, bias=None):
        return F.linear(x, weight, bias)


class MultiStepReasoningRouter(SceneRouter):
    """Process P3, P4, and P5 in order, with a shared descriptor at each step."""

    def __init__(self, num_scenes=3, num_experts=3, topk=1, feat_dim=64, tau=1.0):
        super().__init__(num_scenes, num_experts, topk, feat_dim, tau)
        self.scale_projection = ScaleProjection()
        self.compress = nn.Linear(self.fusion_conv[0].conv.out_channels, feat_dim, bias=False)
        self.gru = nn.GRU(feat_dim, feat_dim, batch_first=True)
        self.h0 = nn.Parameter(torch.zeros(1, 1, feat_dim))
        self.visual_projection = nn.Linear(feat_dim, feat_dim)

    def visual_descriptor(self, features):
        if len(features) != 3 or tuple(x.size(1) for x in features) != (128, 256, 512):
            raise ValueError("expected the three YOLOv7-Tiny scales [128,256,512]")
        joint = super().visual_descriptor(features)
        # Reuse the scale-specific columns of the fusion convolution.
        weight = self.fusion_conv[0].conv.weight[:, :, 0, 0]
        columns = weight.split((128, 256, 512), dim=1)
        descriptors = [
            self.scale_projection(x.mean(dim=(2, 3)), w) for x, w in zip(features, columns)
        ]
        seq = self.compress(torch.stack(descriptors, dim=1)) + joint[:, None, :]
        h0 = self.h0.expand(1, seq.size(0), -1).contiguous()
        _, h = self.gru(seq, h0)
        return self.visual_projection(h[-1])


class FiLM(nn.Module):
    """Apply channel-wise affine modulation after group normalization."""

    def __init__(self, feat_dim, c, groups=32):
        super().__init__()
        self.to_gamma = nn.Linear(feat_dim, c)
        self.to_beta = nn.Linear(feat_dim, c)
        self.norm = nn.GroupNorm(groups, c)

    def forward(self, x, t_embed=None):
        if t_embed is None:
            return self.norm(x)

        if t_embed.dim() == 1:
            t_embed = t_embed.unsqueeze(0).expand(x.size(0), -1)

        gamma = self.to_gamma(t_embed).unsqueeze(-1).unsqueeze(-1)
        beta = self.to_beta(t_embed).unsqueeze(-1).unsqueeze(-1)

        x = self.norm(x)
        return x * (1.0 + gamma) + beta


class ResidualEnhance(nn.Module):
    def __init__(self, enh, c, use_gn=True, groups=32, alpha=0.5, use_film=False, feat_dim=64):
        super().__init__()
        self.enh = enh
        self.norm = nn.GroupNorm(groups, c) if use_gn else nn.BatchNorm2d(c)
        self.alpha = nn.Parameter(torch.tensor(alpha))
        self.film = FiLM(feat_dim, c, groups=groups) if use_film else None

    def forward(self, x, t_embed=None):
        y = self.enh(x)
        y = self.norm(y)
        if self.film is not None and t_embed is not None:
            y = self.film(y, t_embed)
        return x + self.alpha * y


class DomainSpecificBlock(nn.Module):
    def __init__(self, in_channels, mode="fog", use_film=False, feat_dim=64):
        super().__init__()
        mid = in_channels // 2
        self.stem1 = Conv(mid, in_channels, 3)
        self.ta = TripletAttention(in_channels)
        if mode == "fog":
            base_enh = FAFE(in_channels)
        elif mode == "dark":
            base_enh = LLFR(in_channels)
        else:
            base_enh = nn.Sequential(
                Conv(in_channels, in_channels, 3), Conv(in_channels, in_channels, 1)
            )
        self.enh = ResidualEnhance(
            base_enh,
            in_channels,
            use_gn=True,
            groups=32,
            alpha=0.5,
            use_film=use_film,
            feat_dim=feat_dim,
        )
        self.mode = mode

    def forward(self, x, t_embed=None):
        x1, x2 = torch.split(x, x.size(1) // 2, dim=1)
        x1 = self.stem1(x1)
        x1 = self.enh(x1, t_embed)
        x2 = self.stem1(x2)
        x2 = self.ta(x2)
        out = x1 + x2
        return out


class ExpertGroup(nn.Module):
    """Fuse the three expert outputs in fog, dark, clear order."""

    def __init__(self, in_channels, use_film=True, feat_dim=64):
        super().__init__()
        self.fog = DomainSpecificBlock(in_channels, "fog", use_film, feat_dim)
        self.dark = DomainSpecificBlock(in_channels, "dark", use_film, feat_dim)
        self.normal = DomainSpecificBlock(in_channels, "normal", use_film, feat_dim)

    def forward(self, shared_feat, t_embed, route_weights):
        fog_feat = self.fog(shared_feat, t_embed)
        dark_feat = self.dark(shared_feat, t_embed)
        normal_feat = self.normal(shared_feat, t_embed)

        feats = torch.stack([fog_feat, dark_feat, normal_feat], dim=1)
        w = route_weights.view(-1, 3, 1, 1, 1)
        fused = (w * feats).sum(dim=1)
        return fused


class SPPCSPC(nn.Module):
    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5, k=(13, 9, 5)):
        super().__init__()
        c_ = int(2 * c2 * e)
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.m = nn.ModuleList([nn.MaxPool2d(kernel_size=x, stride=1, padding=x // 2) for x in k])
        self.cv3 = Conv(4 * c_, c_, 1, 1)
        self.cv4 = Conv(2 * c_, c2, 1, 1)

    def forward(self, x):
        x1 = self.cv1(x)
        y1 = self.cv3(torch.cat([m(x1) for m in self.m] + [x1], 1))
        y2 = self.cv2(x)
        return self.cv4(torch.cat((y1, y2), dim=1))


class YoloBody(nn.Module):
    """Condition P3 features on fine text during training and scene prototypes at inference."""

    def __init__(
        self,
        anchors_mask,
        num_classes,
        pretrained=False,
        topk=1,
        aux_loss_coef=0.05,
        feat_dim=64,
        use_film=True,
        num_expert_groups: int = 1,
        expert_agg: str = "sum",
        text_backend: Optional[str] = "hf",
        hf_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device=None,
        auto_init_coarse_prototypes: bool = True,
    ):
        super().__init__()
        t = 16  # Base width for the backbone and feature pyramid.
        block_channels = 16
        e = 1
        n = 2
        ids = [-1, -2, -3, -4]

        self.backbone = Backbone(t, block_channels, n, pretrained=pretrained)
        self.scene_router = MultiStepReasoningRouter(
            num_scenes=3, num_experts=3, topk=topk, feat_dim=feat_dim, tau=1.0
        )
        self.aux_loss_coef = aux_loss_coef

        branch_in_channels = t * 4
        self.num_expert_groups = int(num_expert_groups)
        if self.num_expert_groups < 1:
            raise ValueError("num_expert_groups must be at least 1")
        self.expert_agg = expert_agg
        self.expert_groups = nn.ModuleList(
            [
                ExpertGroup(branch_in_channels, use_film=use_film, feat_dim=feat_dim)
                for _ in range(self.num_expert_groups)
            ]
        )
        if self.expert_agg == "cat_conv" and self.num_expert_groups > 1:
            self.expert_merge = Conv(
                branch_in_channels * self.num_expert_groups, branch_in_channels, k=1, s=1
            )
        else:
            self.expert_merge = None

        # Save coarse prototypes with the detector for image-only evaluation.
        self.register_buffer("scene_text_matrix", torch.empty(0), persistent=True)

        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")
        self.sppcspc = SPPCSPC(t * 32, t * 16)
        self.conv_for_P5 = Conv(t * 16, t * 8)
        self.conv_for_feat2 = Conv(t * 16, t * 8)
        self.conv3_for_upsample1 = Multi_Concat_Block(t * 16, t * 4, t * 8, e=e, n=n, ids=ids)
        self.conv_for_P4 = Conv(t * 8, t * 4)
        self.conv_for_feat1 = Conv(t * 8, t * 4)
        self.conv3_for_upsample2 = Multi_Concat_Block(t * 8, t * 2, t * 4, e=e, n=n, ids=ids)
        self.down_sample1 = Conv(t * 4, t * 8, k=3, s=2)
        self.conv3_for_downsample1 = Multi_Concat_Block(t * 16, t * 4, t * 8, e=e, n=n, ids=ids)
        self.down_sample2 = Conv(t * 8, t * 16, k=3, s=2)
        self.conv3_for_downsample2 = Multi_Concat_Block(t * 32, t * 8, t * 16, e=e, n=n, ids=ids)
        self.rep_conv_1 = Conv(t * 4, t * 8, 3, 1)
        self.rep_conv_2 = Conv(t * 8, t * 16, 3, 1)
        self.rep_conv_3 = Conv(t * 16, t * 32, 3, 1)
        self.yolo_head_P3 = nn.Conv2d(t * 8, len(anchors_mask[2]) * (5 + num_classes), 1)
        self.yolo_head_P4 = nn.Conv2d(t * 16, len(anchors_mask[1]) * (5 + num_classes), 1)
        self.yolo_head_P5 = nn.Conv2d(t * 32, len(anchors_mask[0]) * (5 + num_classes), 1)

        self.text_backend = text_backend
        self.device = device or next(self.parameters()).device

        self.text_encoder = None
        self.txt_dim = None
        self.text_projector = None
        if text_backend is not None:
            if text_backend == "hf":
                self.text_encoder = FrozenHFTextEncoder(hf_model_name, device=self.device)
                with torch.no_grad():
                    dummy = self.text_encoder.encode(["test"])
                    self.txt_dim = int(dummy.shape[-1])
            else:
                raise ValueError("text_backend must be 'hf' or None")

            self.text_projector = TextProjector(txt_dim=self.txt_dim, feat_dim=feat_dim)
            freeze_module(self.text_projector)
            self.text_projector.to(self.device)

        if auto_init_coarse_prototypes and (self.text_encoder is not None):
            self.set_scene_prototypes_coarse()

    def train(self, mode=True):
        super().train(mode)
        # Keep dropout disabled when training the detector.
        if self.text_encoder is not None:
            self.text_encoder.eval()
            self.text_projector.eval()
        return self

    @torch.no_grad()
    def set_scene_prototypes_coarse(self, prompts: Optional[Dict[str, List[str]]] = None):
        if self.text_encoder is None:
            raise RuntimeError("Coarse prompt encoding requires the MiniLM text encoder.")
        p = prompts if prompts is not None else DEFAULT_COARSE_PROMPTS
        bank: Dict[str, List[torch.Tensor]] = {}
        for k in ["fog", "dark", "normal"]:
            if k not in p or len(p[k]) == 0:
                raise ValueError(f"coarse prompts for '{k}' missing or empty.")
            embs = self.text_encoder.encode(p[k])
            bank[k] = [e for e in embs]
        W, _ = self.text_projector.build_scene_prototypes(bank, device=self.device)
        self.scene_text_matrix = W.to(self.device)

    @torch.no_grad()
    def _encode_text_batch_generic(self, text_batch) -> Optional[torch.Tensor]:
        if (text_batch is None) or (self.text_encoder is None):
            return None
        if isinstance(text_batch, dict):
            text_batch = [text_batch]
        if not isinstance(text_batch, list) or len(text_batch) == 0:
            return None

        per_image_embeds = []
        feat_dim = self.scene_router.fallback_classifier.in_features

        # Frozen sentence embeddings can be reused across batches.
        cache = None
        if self.training and os.environ.get("C2FX_CACHE_FINE") == "1":
            if self.text_projector.training or self.text_encoder.training:
                raise RuntimeError("Text caching requires evaluation mode for the text modules")
            if not hasattr(self, "_fine_cache"):
                self._fine_cache = {}
                text_modules = (self.text_encoder, self.text_projector)
                if any(p.requires_grad for m in text_modules for p in m.parameters()):
                    raise RuntimeError("Cannot cache trainable projections")
            cache = self._fine_cache
        for item in text_batch:
            sentences: List[str] = []
            if isinstance(item, list):
                sentences.extend([s for s in item if isinstance(s, str) and len(s) > 0])
            elif isinstance(item, dict):
                objs = item.get("objects", [])
                for obj in objs:
                    ps = obj.get("prompts", [])
                    if isinstance(ps, str):
                        sentences.append(ps)
                    elif isinstance(ps, list):
                        sentences.extend([p for p in ps if isinstance(p, str) and len(p) > 0])

            if len(sentences) == 0:
                per_image_embeds.append(None)
                continue

            # Repeated instances each contribute to the per-image mean.
            if cache is not None:
                key = (self.scene_text_matrix.device, torch.is_autocast_enabled(), tuple(sentences))
                if key in cache:
                    per_image_embeds.append(cache[key])
                    continue
            t = self.text_encoder.encode(sentences)
            proj_device = next(self.text_projector.parameters()).device
            t = t.to(proj_device)
            t = self.text_projector.proj(t)
            t = F.normalize(t.float().mean(dim=0), dim=-1)
            if cache is not None:
                cache[key] = t.detach()
            per_image_embeds.append(t)

        if all(v is None for v in per_image_embeds):
            return None

        feats = []
        for v in per_image_embeds:
            if v is None:
                feats.append(self.scene_text_matrix.new_zeros((feat_dim,)))
            else:
                feats.append(v)
        t_embed_img = torch.stack(feats, dim=0)
        return t_embed_img

    def adaptive_fusion(
        self,
        shared_feat,
        route_weights,
        router_feat_embed,
        t_embed_override: Optional[torch.Tensor] = None,
    ):
        if t_embed_override is not None:
            t_embed = t_embed_override
        elif self.scene_text_matrix is not None and self.scene_text_matrix.numel() > 0:
            # Without per-image prompts, condition on the selected scene prototypes.
            t_embed = route_weights @ F.normalize(self.scene_text_matrix, dim=-1)
        else:
            t_embed = router_feat_embed

        fused_list = [g(shared_feat, t_embed, route_weights) for g in self.expert_groups]

        if len(fused_list) == 1:
            fused = fused_list[0]
        else:
            if self.expert_agg == "sum":
                fused = torch.stack(fused_list, dim=0).sum(0)
            elif self.expert_agg == "mean":
                fused = torch.stack(fused_list, dim=0).mean(0)
            elif self.expert_agg == "cat_conv":
                x = torch.cat(fused_list, dim=1)
                fused = self.expert_merge(x) if self.expert_merge is not None else x
            else:
                raise ValueError(f"Unknown expert_agg: {self.expert_agg}")
        return fused

    def forward(self, x, text=None, return_aux=True):
        if text is not None and self.text_encoder is None:
            raise ValueError("Fine text requires the full training model")
        feat1, feat2, feat3 = self.backbone(x)

        route_weights, scene_pred, aux_loss_raw, route_mask, route_logits, router_x = (
            self.scene_router([feat1, feat2, feat3], scene_text_matrix=self.scene_text_matrix)
        )

        # Inject expert features at P3 before the bottom-up path.
        P5 = self.sppcspc(feat3)
        P5_conv = self.conv_for_P5(P5)
        P5_upsample = self.upsample(P5_conv)
        P4 = torch.cat([self.conv_for_feat2(feat2), P5_upsample], 1)
        P4 = self.conv3_for_upsample1(P4)
        P4_conv = self.conv_for_P4(P4)
        P4_upsample = self.upsample(P4_conv)

        t_embed_img = self._encode_text_batch_generic(text) if (text is not None) else None

        fused_feat1 = self.adaptive_fusion(
            self.conv_for_feat1(feat1), route_weights, router_x, t_embed_override=t_embed_img
        )

        P3 = torch.cat([fused_feat1, P4_upsample], 1)
        P3 = self.conv3_for_upsample2(P3)

        P3_downsample = self.down_sample1(P3)
        P4 = torch.cat([P3_downsample, P4], 1)
        P4 = self.conv3_for_downsample1(P4)
        P4_downsample = self.down_sample2(P4)
        P5 = torch.cat([P4_downsample, P5], 1)
        P5 = self.conv3_for_downsample2(P5)

        P3 = self.rep_conv_1(P3)
        P4 = self.rep_conv_2(P4)
        P5 = self.rep_conv_3(P5)

        out2 = self.yolo_head_P3(P3)
        out1 = self.yolo_head_P4(P4)
        out0 = self.yolo_head_P5(P5)

        if return_aux:
            return (
                [out0, out1, out2],
                scene_pred,
                route_weights,
                aux_loss_raw,
                route_mask,
                route_logits,
            )
        return [out0, out1, out2]
