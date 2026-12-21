"""Frozen wrappers for the detector interfaces validated in Experiments 14–15."""
from __future__ import annotations

import hashlib
import sys
import types
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

_TORCHVISION_LIBRARY = torch.library.Library("torchvision", "FRAGMENT")
try:
    _TORCHVISION_LIBRARY.define("nms(Tensor boxes, Tensor scores, float iou_threshold) -> Tensor")
except RuntimeError:
    pass

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"


def stable_seed(dataset: str, sample_id: str, global_seed: int = 202615):
    data = f"{global_seed}|{dataset}|{sample_id}".encode()
    return int.from_bytes(hashlib.sha256(data).digest()[:8], "little") % (2**31 - 1)


def prepare_image(path, detector_id, input_size, device):
    import numpy as np
    from PIL import Image

    if detector_id.startswith("zoomnext_"):
        import cv2
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(path)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return {
            name: torch.from_numpy(cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR))
            .float().div_(255).permute(2, 0, 1).unsqueeze(0).to(device)
            for name, size in (("image_s", 192), ("image_m", 384), ("image_l", 576))
        }
    with Image.open(path) as image:
        rgb = image.convert("RGB").resize((input_size, input_size), Image.Resampling.BILINEAR)
    array = np.asarray(rgb, np.float32) / 255.0
    mean = np.asarray([0.485, 0.456, 0.406], np.float32)
    std = np.asarray([0.229, 0.224, 0.225], np.float32)
    return torch.from_numpy(((array - mean) / std).copy()).permute(2, 0, 1).unsqueeze(0).to(device)


def _freeze(model: nn.Module) -> nn.Module:
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def _b2_decode(model: nn.Module, grids):
    sf, mf, lf = grids
    lms = model.siu_5(l=model.tra_5(lf[3]), m=model.tra_5(mf[3]), s=model.tra_5(sf[3]))
    x = model.hmu_5(lms)
    lms = model.siu_4(l=model.tra_4(lf[2]), m=model.tra_4(mf[2]), s=model.tra_4(sf[2]))
    x = model.hmu_4(lms + F.interpolate(x, size=lms.shape[-2:], mode="bilinear", align_corners=False))
    lms = model.siu_3(l=model.tra_3(lf[1]), m=model.tra_3(mf[1]), s=model.tra_3(sf[1]))
    x = model.hmu_3(lms + F.interpolate(x, size=lms.shape[-2:], mode="bilinear", align_corners=False))
    lms = model.siu_2(l=model.tra_2(lf[0]), m=model.tra_2(mf[0]), s=model.tra_2(sf[0]))
    x = model.hmu_2(lms + F.interpolate(x, size=lms.shape[-2:], mode="bilinear", align_corners=False))
    hmu2 = x
    return model.predictor(model.tra_1(x)), hmu2


class ZoomNeXtDetector:
    def __init__(self, variant: str, checkpoint: str | Path, device: torch.device):
        sys.path.insert(0, str(MODELS / "ZoomNeXt"))
        if variant == "b2":
            from methods.zoomnext.zoomnext import PvtV2B2_ZoomNeXt
            self.model = PvtV2B2_ZoomNeXt(pretrained=False).to(device)
        elif variant == "b4":
            from methods.zoomnext.zoomnext import PvtV2B4_ZoomNeXt
            self.model = PvtV2B4_ZoomNeXt(pretrained=False).to(device)
        else:
            raise ValueError("ZoomNeXt variant must be b2 or b4")
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state, strict=True)
        self.model = _freeze(self.model)
        self.device = device
        self.input_size = 384

    @torch.inference_mode()
    def extract_logits(self, data):
        grids = [self.model.normalize_encoder(data[key]) for key in ("image_s", "image_m", "image_l")]
        return _b2_decode(self.model, grids)

    @torch.inference_mode()
    def extract(self, data):
        logits, feature = self.extract_logits(data)
        return logits.sigmoid(), feature


class BGNetDetector:
    def __init__(self, checkpoint: str | Path, device: torch.device, source: Path):
        sys.path.insert(0, str(source))
        import net.bgnet as bgnet
        original = bgnet.res2net50_v1b_26w_4s
        bgnet.res2net50_v1b_26w_4s = lambda pretrained=False: original(pretrained=False)
        try:
            self.model = bgnet.Net().to(device)
        finally:
            bgnet.res2net50_v1b_26w_4s = original
        self.model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
        self.model = _freeze(self.model)
        self.device, self.input_size = device, 416

    @torch.inference_mode()
    def extract_logits(self, image: torch.Tensor):
        selected = []
        hook = self.model.reduce1.register_forward_hook(lambda _m, _i, out: selected.append(out))
        outputs = self.model(image)
        hook.remove()
        return outputs[2], selected[0]

    @torch.inference_mode()
    def extract(self, image):
        logits, feature = self.extract_logits(image)
        return logits.sigmoid(), feature


class SINetV2Detector:
    def __init__(self, checkpoint: str | Path, device: torch.device):
        sys.path.insert(0, str(MODELS / "SINet-V2"))
        from lib.Network_Res2Net_GRA_NCD import Network
        self.model = Network(imagenet_pretrained=False).to(device)
        self.model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
        self.model = _freeze(self.model)
        self.device, self.input_size = device, 352

    @torch.inference_mode()
    def extract_logits(self, image: torch.Tensor):
        selected = []
        hook = self.model.RS3.medium_gra.register_forward_hook(lambda _m, _i, out: selected.append(out[0]))
        outputs = self.model(image)
        hook.remove()
        return outputs[-1], selected[0]

    @torch.inference_mode()
    def extract(self, image):
        logits, feature = self.extract_logits(image)
        return logits.sigmoid(), feature


def _install_camo_compat(source: Path):
    diffusion_dir = source / "denoising-diffusion-pytorch/denoising_diffusion_pytorch"
    package = types.ModuleType("denoising_diffusion_pytorch")
    package.__path__ = [str(diffusion_dir)]
    sys.modules["denoising_diffusion_pytorch"] = package
    mmcv = types.ModuleType("mmcv")
    cnn = types.ModuleType("mmcv.cnn")

    class ConvModule(nn.Module):
        def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0,
                     dilation=1, groups=1, bias="auto", norm_cfg=None, act_cfg=None, **kwargs):
            super().__init__()
            use_bias = (norm_cfg is None) if bias == "auto" else bool(bias)
            self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding,
                                  dilation, groups, bias=use_bias)
            self.bn = nn.BatchNorm2d(out_channels) if norm_cfg is not None else None
            self.activate = nn.ReLU(inplace=True) if act_cfg is None or act_cfg else nn.Identity()

        def forward(self, x):
            x = self.conv(x)
            return self.activate(self.bn(x) if self.bn is not None else x)

    cnn.ConvModule = ConvModule
    mmcv.cnn = cnn
    sys.modules["mmcv"] = mmcv
    sys.modules["mmcv.cnn"] = cnn
    sys.path.insert(0, str(source))


class CamoDiffusionDetector:
    def __init__(self, checkpoint: str | Path, device: torch.device, source: Path):
        _install_camo_compat(source)
        from model.net import net as Denoiser
        from model.SimpleDiffSef import CondGaussianDiffusion
        original_init = Denoiser._init_weights
        Denoiser._init_weights = lambda _self: None
        try:
            denoiser = Denoiser(class_num=1, mask_chans=1)
        finally:
            Denoiser._init_weights = original_init
        self.model = CondGaussianDiffusion(denoiser, image_size=384, channels=1, cond_channels=3,
                                           pred_objective="x0", noise_d=70,
                                           num_sample_steps=10, clip_sample_denoised=True)
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.model.load_state_dict(payload["model"], strict=True)
        self.model = _freeze(self.model.to(device))
        self.device, self.input_size = device, 384

    @torch.inference_mode()
    def extract(self, image: torch.Tensor, native_size: tuple[int, int]):
        selected = []
        hook = self.model.model.decode_head.pred.register_forward_pre_hook(
            lambda _m, inputs: selected.append(inputs[0].detach()))
        try:
            self.model.sample(image, verbose=False)
            history = torch.cat(self.model.history, dim=1).float()
        finally:
            hook.remove()
        if len(selected) != 10:
            raise RuntimeError(f"expected ten mask-head calls, got {len(selected)}")
        mean_native = F.interpolate(history.mean(dim=1, keepdim=True), size=native_size,
                                    mode="bilinear", align_corners=False)
        minimum = mean_native.amin(dim=(-2, -1), keepdim=True)
        maximum = mean_native.amax(dim=(-2, -1), keepdim=True)
        probability = (mean_native - minimum) / (maximum - minimum + 1e-8)
        native_history = F.interpolate(history, size=native_size, mode="bilinear", align_corners=False)
        positive_vote = (native_history > 0).float().mean(dim=1, keepdim=True)
        native = probability * (positive_vote > 0.5).float()
        p0 = F.interpolate(native, size=(384, 384), mode="bilinear", align_corners=False)
        feature = F.interpolate(selected[-1], size=(96, 96), mode="bilinear", align_corners=False)
        return p0, feature, native


DETECTORS = ("zoomnext_b2", "zoomnext_b4", "bgnet", "sinet_v2", "camodiffusion")


def make_detector(detector_id, checkpoint, device, source=None):
    if detector_id in ("zoomnext_b2", "zoomnext_b4"):
        return ZoomNeXtDetector(detector_id[-2:], checkpoint, device)
    if detector_id == "sinet_v2":
        return SINetV2Detector(checkpoint, device)
    detector_class = {"bgnet": BGNetDetector, "camodiffusion": CamoDiffusionDetector}[detector_id]
    if source is None:
        source = MODELS / ("BGNet" if detector_id == "bgnet" else "CamoDiffusion")
    return detector_class(checkpoint, device, Path(source).resolve())
