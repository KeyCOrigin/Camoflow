"""Frozen detector adapters for the five main-experiment checkpoints."""

import hashlib
import importlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

from . import legacy_cv2
from .head import FlowHead
from .zoom_decoder import decode_b2_with_boundary

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = json.loads((ROOT / "configs/detectors.json").read_text())
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class Detector:
    def __init__(self, name, weights, repo, device):
        self.name = name
        self.config = CONFIGS[name]
        self.device = torch.device(device)
        self.size = self.config["size"]
        if sha256(weights) != self.config["detector_sha256"]:
            raise ValueError(f"Detector checkpoint SHA256 mismatch for {name}")
        state = torch.load(weights, map_location="cpu", weights_only=True)
        repo = Path(
            repo or ROOT / "third_party" / self.config["repo_directory"]
        ).resolve()
        if not repo.is_dir():
            raise FileNotFoundError(f"Detector source directory is missing: {repo}")
        sys.path.insert(0, str(repo))
        self.feature_module = None
        if name.startswith("zoomnext"):
            module = importlib.import_module("methods.zoomnext.zoomnext")
            model = getattr(module, self.config["class"])(pretrained=False)
        elif name == "sinet_v2":
            from lib.Network_Res2Net_GRA_NCD import Network

            model = Network(imagenet_pretrained=False)
            self.feature_module = model.RS3.medium_gra
        elif name == "bgnet":
            from net import bgnet

            backbone = bgnet.res2net50_v1b_26w_4s
            with patch.object(
                bgnet,
                "res2net50_v1b_26w_4s",
                lambda pretrained=False: backbone(pretrained=False),
            ):
                model = bgnet.Net()
            self.feature_module = model.reduce1
        else:
            from configs.config import config
            from models.birefnet_v2 import BiRefNetV2
            from utils import check_state_dict

            config.size = config.ir_size = config.or_size = config.max_size = (
                1024,
                1024,
            )
            config.compile = config.compile_inference = config.bf16_inference = False
            model = BiRefNetV2(bb_pretrained=False).float()
            state = check_state_dict(state)
            self.feature_module = model.decoder.decoder_blocks[3]
            torch.set_float32_matmul_precision("high")

        model.load_state_dict(state, strict=True)
        self.model = model.to(self.device).eval().requires_grad_(False)

    def prepare(self, image):
        if self.name.startswith("zoomnext"):
            rgb = legacy_cv2.cvtColor(
                read_image(legacy_cv2, image), legacy_cv2.COLOR_BGR2RGB
            )
            return {
                f"image_{key}": torch.from_numpy(
                    legacy_cv2.resize(
                        rgb, (size, size), interpolation=legacy_cv2.INTER_LINEAR
                    ).copy()
                )
                .float()
                .div_(255)
                .permute(2, 0, 1)
                for key, size in zip(("s", "m", "l"), (192, 384, 576))
            }
        if self.name == "birefnet_v2_cod":
            import cv2

            bgr = cv2.resize(
                read_image(cv2, image),
                (self.size, self.size),
                interpolation=cv2.INTER_LINEAR,
            )
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        else:
            with Image.open(image) as source:
                rgb = np.asarray(
                    source.convert("RGB").resize(
                        (self.size, self.size), Image.Resampling.BILINEAR
                    )
                )
        array = (np.asarray(rgb, dtype=np.float32) / 255.0 - MEAN) / STD
        return torch.from_numpy(array).permute(2, 0, 1)

    @torch.inference_mode()
    def extract(self, images):
        if self.feature_module is None:
            grids = [
                self.model.normalize_encoder(images[key].to(self.device))
                for key in ("image_s", "image_m", "image_l")
            ]
            logits, feature, _ = decode_b2_with_boundary(self.model, grids)
        else:
            features = []
            hook = self.feature_module.register_forward_hook(
                lambda module, inputs, output: features.append(
                    output[0] if self.name == "sinet_v2" else output
                )
            )
            try:
                with torch.autocast(
                    "cuda",
                    dtype=torch.bfloat16,
                    enabled=self.name == "birefnet_v2_cod"
                    and self.device.type == "cuda",
                ):
                    outputs = self.model(images.to(self.device))
            finally:
                hook.remove()
            if len(features) != 1:
                raise RuntimeError(
                    f"Expected one decoder feature, found {len(features)}"
                )
            feature = features[0]
            logits = outputs[2] if self.name == "bgnet" else outputs[-1]
        return logits.float(), feature.float()


def read_image(cv, path):
    image = cv.imread(str(path), cv.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return image


class Refiner(nn.Module):
    def __init__(self, detector, checkpoint, device):
        super().__init__()
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.name = detector
        channels = CONFIGS[detector]["feature_channels"]
        self.head = FlowHead()
        self.head.load_state_dict(state.get("head", state.get("model")), strict=True)
        self.project = None
        if channels != 64:
            self.project = nn.Conv2d(channels, 64, 1)
            self.project.load_state_dict(
                {
                    "weight": state["adapter"]["project.weight"],
                    "bias": state["adapter"]["project.bias"],
                },
                strict=True,
            )
        elif state.get("adapter") is not None:
            raise ValueError("Unexpected adapter for a native 64-channel detector")
        self.to(device).eval().requires_grad_(False)

    @torch.inference_mode()
    def forward(self, logits, feature):
        p0 = logits.sigmoid()
        large_model = self.name == "birefnet_v2_cod"
        if large_model:
            # Match the Exp18 detector cache before the head forward.
            p0, feature = p0.half().float(), feature.half().float()
        if self.project is not None:
            feature = self.project(feature)
            target_size = (p0.shape[-2] // 4, p0.shape[-1] // 4)
            if feature.shape[-2:] != target_size:
                feature = F.interpolate(
                    feature, size=target_size, mode="bilinear", align_corners=False
                )
        with torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=large_model and p0.is_cuda
        ):
            velocity = self.head(feature, p0, p0.new_zeros(len(p0)))
        full = (p0 + velocity.float()).clamp(0, 1)
        return p0, full, p0 + 0.9 * (full - p0)
