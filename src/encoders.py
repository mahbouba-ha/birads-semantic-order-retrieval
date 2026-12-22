"""Frozen image encoders that can run in the same streaming pass, with licence and provenance recorded.

ResNet-18 (ImageNet) is the protocol's primary controlled backbone. Protocol 1.1.0 (amendment A1) makes ResNet-50
(ImageNet) and DINOv2 ViT-S/14 mandatory visual baselines and Mammo-CLIP B5 a domain-specific baseline when its
checkpoint passes the strict loader; HI compares with the strongest of them, selected on development data only.

Input families
  'protocol224'  the frozen protocol preprocessing (percentile window [0.5, 99.5], pad to square, 224 bilinear,
                 grey x3, ImageNet mean/std). ResNet-18, ResNet-50 and DINOv2 use it, so they can also be computed
                 later from the bank's stored 224 crops without any download.
  'mammoclip'    the raw crop, rescaled to Mammo-CLIP's pretraining pixel spacing (full image resized to 1520 rows,
                 so factor 1520 / full-image rows, taken from the ROI mask's height), min-max scaled to [0, 1], then
                 (x - 0.3089279) / 0.25053555 on one channel, as in the Mammo-CLIP repository's classifier code.
                 Needs the raw crop: compute it in the streaming pass, or later by crop-only re-streaming.
"""
import hashlib, os, time
from pathlib import Path

import numpy as np

REGISTRY = {
    "resnet18": {"family": "protocol224", "dim": 512, "source": "torchvision ResNet18_Weights.IMAGENET1K_V1",
                 "licence": "torchvision code BSD-3-Clause; weights trained on ImageNet-1k (research use under ImageNet terms)",
                 "role": "primary controlled backbone; eligible visual baseline (protocol 1.1.0)"},
    "resnet18_448": {"family": "protocol448", "dim": 512, "source": "torchvision ResNet18_Weights.IMAGENET1K_V1 (same weights as resnet18), input 448 x 448",
                     "licence": "torchvision code BSD-3-Clause; weights trained on ImageNet-1k (research use under ImageNet terms)",
                     "role": "resolution investigation (protocol 1.1.1, A4): used in place of resnet18 for a task only if the label-free rule selects 448"},
    "resnet50": {"family": "protocol224", "dim": 2048, "source": "torchvision ResNet50_Weights.IMAGENET1K_V2",
                 "licence": "torchvision code BSD-3-Clause; weights trained on ImageNet-1k (research use under ImageNet terms)",
                 "role": "mandatory conventional visual baseline (protocol 1.1.0)"},
    "dinov2_vits14": {"family": "protocol224", "dim": 384, "source": "Hugging Face facebook/dinov2-small (DINOv2 ViT-S/14, LVD-142M), CLS token after final layer norm",
                      "licence": "Apache-2.0 (code and weights)", "role": "mandatory self-supervised visual baseline (protocol 1.1.0)"},
    "mammoclip_b5": {"family": "mammoclip", "dim": 2048, "source": "Mammo-CLIP EfficientNet-B5 image encoder, checkpoint b5-model-best-epoch-7.tar (huggingface.co/shawn24/Mammo-CLIP), GeM pooling p = 3",
                     "licence": "checkpoints: CC BY 4.0 (Hugging Face model card); repository code: CC BY-NC-SA 4.0 (not copied here); pretraining data: UPMC screening mammograms and VinDr-Mammo, no CBIS-DDSM or DDSM",
                     "role": "domain-specific visual baseline if its checkpoint passes the strict loader (protocol 1.1.0); off by default"},
}
MAMMOCLIP_MEAN, MAMMOCLIP_STD, MAMMOCLIP_ROWS = 0.3089279, 0.25053555408335154, 1520


def sha256_file(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def _build_mammoclip(ckpt_path, device):
    """Build timm tf_efficientnet_b5 (1 input channel), load the 'image_encoder.model.*' weights of a Mammo-CLIP
    checkpoint, and refuse unless every backbone tensor was loaded with matching shape."""
    import timm, torch
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck["model"] if "model" in ck else ck
    name = ck.get("config", {}).get("model", {}).get("image_encoder", {}).get("name", "tf_efficientnet_b5_ns") if isinstance(ck, dict) else "tf_efficientnet_b5_ns"
    try:
        m = timm.create_model(name, pretrained=False, in_chans=1, num_classes=0, global_pool="")
    except Exception:
        m = timm.create_model("tf_efficientnet_b5.ns_jft_in1k", pretrained=False, in_chans=1, num_classes=0, global_pool="")
    sub = {k[len("image_encoder.model."):]: v for k, v in sd.items() if k.startswith("image_encoder.model.")}
    own = m.state_dict()
    usable = {k: v for k, v in sub.items() if k in own and own[k].shape == v.shape}
    missing = [k for k in own if k not in usable]
    if not sub or missing:
        raise RuntimeError(f"Mammo-CLIP checkpoint does not match the backbone: {len(usable)}/{len(own)} tensors loadable; "
                           f"first missing: {missing[:5]}. Refusing to produce embeddings from a partly random network.")
    m.load_state_dict(usable, strict=True); m.eval().to(device)
    return m, {"checkpoint_sha256": sha256_file(ckpt_path), "timm_name": name, "tensors_loaded": len(usable), "tensors_in_backbone": len(own)}


class EncoderSet:
    """Holds the selected encoders; embed_batch() runs every encoder on one batch of views."""

    def __init__(self, names, device="cpu", weights="pretrained", mammoclip_ckpt=None):
        import torch, torchvision
        self.names = list(names); self.device = device; self.models, self.prov = {}, {}
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        pre = weights != "none"
        for n in self.names:
            if n not in REGISTRY:
                raise ValueError(f"unknown encoder {n}; known: {list(REGISTRY)}")
            info = dict(REGISTRY[n]); info["pretrained"] = pre
            if n in ("resnet18", "resnet18_448"):
                m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pre else None); m.fc = torch.nn.Identity()
            elif n == "resnet50":
                m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2 if pre else None); m.fc = torch.nn.Identity()
                if pre:   # torchvision checks the file's SHA-256 prefix (11ad3fa6) when it loads from the hub cache
                    ck = Path(torch.hub.get_dir()) / "checkpoints" / "resnet50-11ad3fa6.pth"
                    if ck.exists():
                        info["checkpoint_sha256"] = sha256_file(ck)
            elif n == "dinov2_vits14":
                from transformers import Dinov2Config, Dinov2Model
                local = os.environ.get("CBIS_DINOV2_DIR")   # a folder with config.json and model.safetensors of facebook/dinov2-small
                if pre and local:
                    # transformers maps the checkpoint's key names to its own; every key must be used and none left missing
                    m, li = Dinov2Model.from_pretrained(local, output_loading_info=True)
                    bad = {k: v for k, v in li.items() if v}
                    if bad:
                        raise RuntimeError(f"DINOv2 checkpoint does not match the model: {str(bad)[:300]}. Refusing a partly random network.")
                    info.update({"checkpoint_sha256": sha256_file(Path(local) / "model.safetensors"), "loading_info": "no missing, unexpected or mismatched keys",
                                 "loaded_from": "local copy of facebook/dinov2-small"})
                else:
                    m = Dinov2Model.from_pretrained("facebook/dinov2-small") if pre else Dinov2Model(Dinov2Config(hidden_size=384, num_hidden_layers=12, num_attention_heads=6, intermediate_size=1536, patch_size=14, image_size=518))
            elif n == "mammoclip_b5":
                if pre:
                    if not mammoclip_ckpt or not Path(mammoclip_ckpt).exists():
                        raise FileNotFoundError("mammoclip_b5 needs MAMMOCLIP_CKPT: the downloaded b5-model-best-epoch-7.tar")
                    m, extra = _build_mammoclip(mammoclip_ckpt, device); info.update(extra)
                else:
                    import timm
                    m = timm.create_model("tf_efficientnet_b5", pretrained=False, in_chans=1, num_classes=0, global_pool="")
            if n != "mammoclip_b5" or not pre:
                m.eval().to(device)
            for p_ in m.parameters():
                p_.requires_grad_(False)
            self.models[n] = m; self.prov[n] = info
        self.gpu_peak_mb = {n: None for n in self.names}; self.seconds = {n: 0.0 for n in self.names}

    def _forward(self, n, x):
        import torch
        m = self.models[n]
        if n == "dinov2_vits14":
            return m(pixel_values=x).pooler_output
        if n == "mammoclip_b5":
            f = m.forward_features(x) if hasattr(m, "forward_features") else m(x)
            return torch.nn.functional.avg_pool2d(f.clamp(min=1e-6).pow(3), (f.size(-2), f.size(-1))).pow(1.0 / 3).flatten(1)   # GeM, p = 3
        return m(x)

    def sizes(self):
        """Input sizes the selected protocol-family encoders need (224 always)."""
        return sorted({224} | {int(REGISTRY[n]["family"][8:]) for n in self.names if REGISTRY[n]["family"].startswith("protocol")})

    def embed_batch(self, imgs224=None, raw_crops=None, full_rows=None, batch=32, imgs_by_size=None):
        """imgs224: (n, 224, 224) float in [0, 1] (protocol preprocessing before normalisation);
        raw_crops / full_rows: lists of raw crop arrays and full-image heights (only for 'mammoclip' family).
        Returns {encoder: (n, dim) float32}."""
        import torch
        out = {}
        for n in self.names:
            fam = REGISTRY[n]["family"]; t = time.time()
            if self.device.startswith("cuda"):
                torch.cuda.reset_peak_memory_stats()
            res = []
            with torch.no_grad():
                if fam.startswith("protocol"):
                    size = int(fam[8:]); src = imgs224 if size == 224 else (imgs_by_size or {}).get(size)
                    if src is None:
                        raise ValueError(f"{n} needs {size} x {size} inputs")
                    for i in range(0, len(src), batch):
                        x = torch.from_numpy(np.asarray(src[i:i + batch], np.float32)).to(self.device)[:, None].repeat(1, 3, 1, 1)
                        res.append(self._forward(n, (x - self.mean) / self.std).float().cpu().numpy())
                else:
                    for a, rows in zip(raw_crops, full_rows):   # one at a time: crops differ in size
                        x = torch.from_numpy(mammoclip_input(a, rows)).to(self.device)[None, None]
                        res.append(self._forward(n, x).float().cpu().numpy())
            out[n] = np.concatenate(res).astype(np.float32) if res else np.zeros((0, REGISTRY[n]["dim"]), np.float32)
            self.seconds[n] += time.time() - t
            if self.device.startswith("cuda"):
                mb = torch.cuda.max_memory_allocated() / 2**20; self.gpu_peak_mb[n] = round(max(self.gpu_peak_mb[n] or 0, mb), 1)
        return out


def mammoclip_input(crop, full_rows, min_side=64):
    """Raw crop -> Mammo-CLIP input at its pretraining pixel spacing (see module docstring)."""
    from PIL import Image
    a = crop.astype(np.float32); s = MAMMOCLIP_ROWS / float(full_rows)
    h, w = a.shape; nh, nw = max(min_side, int(round(h * s))), max(min_side, int(round(w * s)))
    a = np.array(Image.fromarray(a).resize((nw, nh), Image.BILINEAR), dtype=np.float32)   # writable copy
    a -= a.min(); a /= max(a.max(), 1e-6)
    return ((a - MAMMOCLIP_MEAN) / MAMMOCLIP_STD).astype(np.float32)
