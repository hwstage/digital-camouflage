"""IC-Light weather backgrounds with edge/depth/semantic-layout conditioning.

Independent concretization of AdvTiles' unspecified Tw operator: IC-Light SD1.5
FC + three pretrained ControlNet v1.1 branches, conditioned on the whole scene.
It is NOT an author-released AdvTiles pipeline. Model inference wiring follows
lllyasviel/IC-Light (Apache-2.0); ControlNet/model licenses remain with upstreams.
"""

from pathlib import Path
import argparse
import ast
import hashlib
import json
import os
import re
import time

import cv2
import numpy as np
from PIL import Image, ImageOps, ImageEnhance
import torch
import torch.nn.functional as F

from camouflage.advtiles_train import background_manifest
from camouflage.config import save_json, seed_everything, file_sha256

ROOT = Path(__file__).resolve().parents[1]
BASE = "stablediffusionapi/realistic-vision-v51"
BASE_REVISION = "19e3643d7d963c156d01537188ec08f0b79a514a"
IC_REVISION = "9cad1878695f546a7fb9eaca14e2a89131ba5ffe"
CONDITIONS = {
    "sun": "bright sunny daylight, clear sky, natural sunlight, outdoor scene",
    "rain": "rainy overcast weather, rain falling, wet ground, diffuse gray sky, outdoor scene",
    "dusk": "dusk, sunset twilight, warm orange evening sky, outdoor scene",
    "night": "dark nighttime, dark blue sky, dim moonlight, no sunlight, outdoor scene",
}
INITIAL_EXPOSURE = {"sun": 1.0, "rain": 0.8, "dusk": 0.65, "night": 0.2}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/processed/advtiles-backgrounds")
    parser.add_argument(
        "--limit-per-split",
        type=int,
        default=0,
        help="0 generates every source; smoke only otherwise",
    )
    parser.add_argument("--steps", type=int, default=30)
    args = parser.parse_args()
    out = ROOT / args.output
    out.mkdir(parents=True, exist_ok=True)
    cache = ROOT / ".cache/huggingface"
    os.environ["HF_HOME"] = str(cache)
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    seed_everything(42)
    from huggingface_hub import HfApi, hf_hub_download
    from diffusers import (
        AutoencoderKL,
        UNet2DConditionModel,
        ControlNetModel,
        StableDiffusionControlNetImg2ImgPipeline,
        DPMSolverMultistepScheduler,
    )
    from transformers import (
        CLIPTokenizer,
        CLIPTextModel,
        AutoImageProcessor,
        AutoModelForDepthEstimation,
        AutoModelForSemanticSegmentation,
    )
    from safetensors.torch import load_file

    repositories = [
        "lllyasviel/control_v11p_sd15_canny",
        "lllyasviel/control_v11f1p_sd15_depth",
        "lllyasviel/control_v11p_sd15_seg",
        "Intel/dpt-hybrid-midas",
        "nvidia/segformer-b0-finetuned-ade-512-512",
    ]
    revision_file = out / "revisions.json"
    if revision_file.exists():
        revisions = json.loads(revision_file.read_text())
    else:
        api = HfApi()
        revisions = {repo: api.model_info(repo).sha for repo in repositories}
        revisions.update({BASE: BASE_REVISION, "lllyasviel/ic-light": IC_REVISION})
        save_json(revision_file, revisions)

    def options(repo):
        return dict(revision=revisions[repo], cache_dir=str(cache))

    provenance = {
        "revisions": revisions,
        "conditions": CONDITIONS,
        "initial_exposure": INITIAL_EXPOSURE,
        "steps": args.steps,
        "strength": 0.55,
        "cfg": 6.0,
        "control_scales": [0.4, 0.4, 0.2],
        "size": 512,
        "base_sources": "INRIA negative images; source-disjoint splits",
        "method": "IC-Light FC whole-scene latent conditioning + canny/depth/ADE20K ControlNets; local choice of unpublished Tw",
        "source_manifest": background_manifest(ROOT, 42),
        "seed_rule": "420000 + split_index*10000 + source_index*4 + condition_index",
    }
    if (out / "protocol.json").exists() and json.loads(
        (out / "protocol.json").read_text()
    ) != provenance:
        raise RuntimeError("Background protocol changed; choose a new output directory")
    save_json(out / "protocol.json", provenance)
    print(json.dumps({"phase": "loading_models", "revisions": revisions}), flush=True)
    tokenizer = CLIPTokenizer.from_pretrained(BASE, subfolder="tokenizer", **options(BASE))
    text_encoder = CLIPTextModel.from_pretrained(
        BASE, subfolder="text_encoder", torch_dtype=torch.float16, **options(BASE)
    )
    vae = AutoencoderKL.from_pretrained(
        BASE, subfolder="vae", torch_dtype=torch.float16, **options(BASE)
    )
    unet = UNet2DConditionModel.from_pretrained(
        BASE, subfolder="unet", torch_dtype=torch.float32, **options(BASE)
    )
    original = unet.conv_in
    expanded = torch.nn.Conv2d(
        8, original.out_channels, original.kernel_size, original.stride, original.padding
    )
    with torch.no_grad():
        expanded.weight.zero_()
        expanded.weight[:, :4].copy_(original.weight)
        expanded.bias.copy_(original.bias)
    unet.conv_in = expanded
    offset_path = hf_hub_download(
        "lllyasviel/ic-light", "iclight_sd15_fc.safetensors", **options("lllyasviel/ic-light")
    )
    delta = load_file(offset_path)
    base = unet.state_dict()
    if set(base) != set(delta):
        raise RuntimeError("IC-Light offset keys do not match base UNet")
    unet.load_state_dict({key: base[key] + delta[key] for key in base}, strict=True)
    del delta, base, expanded, original
    original_forward = unet.forward

    def conditioned_forward(sample, timestep, encoder_hidden_states, **kwargs):
        extra = dict(kwargs.get("cross_attention_kwargs") or {})
        condition = extra.pop("concat_conds").to(sample)
        if sample.shape[0] % condition.shape[0]:
            raise ValueError("IC-Light condition/CFG batch mismatch")
        condition = condition.repeat(sample.shape[0] // condition.shape[0], 1, 1, 1)
        kwargs["cross_attention_kwargs"] = extra
        return original_forward(
            torch.cat([sample, condition], 1), timestep, encoder_hidden_states, **kwargs
        )

    unet.forward = conditioned_forward
    controls = [
        ControlNetModel.from_pretrained(repo, torch_dtype=torch.float16, **options(repo))
        for repo in repositories[:3]
    ]
    scheduler = DPMSolverMultistepScheduler(
        num_train_timesteps=1000,
        beta_start=0.00085,
        beta_end=0.012,
        beta_schedule="scaled_linear",
        algorithm_type="sde-dpmsolver++",
        use_karras_sigmas=True,
        steps_offset=1,
    )
    pipe = StableDiffusionControlNetImg2ImgPipeline(
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        unet=unet.to(dtype=torch.float16),
        controlnet=controls,
        scheduler=scheduler,
        safety_checker=None,
        requires_safety_checker=False,
        feature_extractor=None,
    ).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    from diffusers.utils import logging

    logging.set_verbosity_error()
    for model in [pipe.vae, pipe.text_encoder, pipe.unet, pipe.controlnet]:
        model.eval().requires_grad_(False)
    depth_repo, seg_repo = repositories[3:]
    depth_processor = AutoImageProcessor.from_pretrained(depth_repo, **options(depth_repo))
    depth_model = (
        AutoModelForDepthEstimation.from_pretrained(depth_repo, **options(depth_repo))
        .cuda()
        .eval()
        .requires_grad_(False)
    )
    seg_processor = AutoImageProcessor.from_pretrained(seg_repo, **options(seg_repo))
    seg_model = (
        AutoModelForSemanticSegmentation.from_pretrained(seg_repo, **options(seg_repo))
        .cuda()
        .eval()
        .requires_grad_(False)
    )
    # The public ControlNet model card supplies its ADE20K color convention.
    card = Path(
        hf_hub_download(repositories[2], "README.md", **options(repositories[2]))
    ).read_text()
    match = re.search(r"ada_palette\s*=\s*np.asarray\((\[.*?\])\)", card, re.S)
    if match is None:
        raise RuntimeError("Could not recover documented ADE palette")
    palette = np.asarray(ast.literal_eval(match.group(1)), dtype=np.uint8)
    if palette.shape != (151, 3):
        raise RuntimeError(f"Unexpected ADE palette shape {palette.shape}")
    save_json(
        out / "model-integrity.json",
        {
            "iclight_offset_sha256": file_sha256(Path(offset_path)),
            "ade_palette_sha256": hashlib.sha256(palette.tobytes()).hexdigest(),
        },
    )
    started = time.perf_counter()
    manifest = {"train": [], "validation": [], "test": []}
    for split_index, (split, sources) in enumerate(provenance["source_manifest"].items()):
        if args.limit_per_split:
            sources = sources[: args.limit_per_split]
        for source_index, source in enumerate(sources):
            folder = out / split / Path(source["path"]).stem
            folder.mkdir(parents=True, exist_ok=True)
            records = []
            for condition in CONDITIONS:
                target = folder / (condition + ".png")
                metadata = target.with_suffix(".json")
                if target.exists() and metadata.exists():
                    row = json.loads(metadata.read_text())
                    if (
                        row["sha256"] != file_sha256(target)
                        or row["source_sha256"] != source["sha256"]
                    ):
                        raise RuntimeError("Existing generated background integrity mismatch")
                    records.append(row)
            if len(records) != 4:
                with Image.open(ROOT / source["path"]) as original_image:
                    image = ImageOps.fit(
                        original_image.convert("RGB"), (512, 512), method=Image.Resampling.LANCZOS
                    )
                with torch.inference_mode():
                    inputs = depth_processor(images=image, return_tensors="pt").to("cuda")
                    depth = depth_model(**inputs).predicted_depth[:, None]
                    depth = F.interpolate(
                        depth, size=(512, 512), mode="bicubic", align_corners=False
                    )[0, 0]
                    depth = (depth - depth.min()) / (depth.max() - depth.min()).clamp_min(1e-6)
                    depth_image = Image.fromarray(
                        (depth.cpu().numpy() * 255).astype(np.uint8)
                    ).convert("RGB")
                    labels = seg_model(
                        **seg_processor(images=image, return_tensors="pt").to("cuda")
                    ).logits
                    labels = F.interpolate(
                        labels, size=(512, 512), mode="bilinear", align_corners=False
                    )[0].argmax(0)
                    layout_image = Image.fromarray(palette[labels.cpu().numpy() + 1])
                    edge_image = Image.fromarray(cv2.Canny(np.asarray(image), 100, 200)).convert(
                        "RGB"
                    )
                    image.save(folder / "original.png")
                    for name, prior in [
                        ("edge", edge_image),
                        ("depth", depth_image),
                        ("layout", layout_image),
                    ]:
                        prior.save(folder / (name + ".png"))
                    initialized = [
                        ImageEnhance.Brightness(image).enhance(INITIAL_EXPOSURE[c])
                        for c in CONDITIONS
                    ]
                    tensor = torch.stack(
                        [
                            torch.from_numpy(np.asarray(item).copy()).permute(2, 0, 1)
                            for item in initialized
                        ]
                    )
                    tensor = tensor.cuda().to(pipe.vae.dtype) / 127.5 - 1
                    latent = (
                        pipe.vae.encode(tensor).latent_dist.mode() * pipe.vae.config.scaling_factor
                    )
                    generators = [
                        torch.Generator(device="cuda").manual_seed(
                            420000 + split_index * 10000 + source_index * 4 + i
                        )
                        for i in range(4)
                    ]
                    # Whole-scene concat conditioning preserves structural content.
                    # The three additional branches explicitly consume E, D and L.
                    images = pipe(
                        prompt=list(CONDITIONS.values()),
                        negative_prompt=[
                            "person, people, human, text, watermark, distorted geometry"
                        ]
                        * 4,
                        image=initialized,
                        control_image=[edge_image, depth_image, layout_image],
                        strength=0.55,
                        num_inference_steps=args.steps,
                        guidance_scale=6.0,
                        generator=generators,
                        controlnet_conditioning_scale=[0.4, 0.4, 0.2],
                        cross_attention_kwargs={"concat_conds": latent},
                    ).images
                records = []
                for condition_index, (condition, generated) in enumerate(zip(CONDITIONS, images)):
                    target = folder / (condition + ".png")
                    generated.save(target)
                    row = {
                        "path": str(target.relative_to(ROOT)),
                        "sha256": file_sha256(target),
                        "source_path": source["path"],
                        "source_sha256": source["sha256"],
                        "condition": condition,
                        "seed": 420000 + split_index * 10000 + source_index * 4 + condition_index,
                    }
                    save_json(target.with_suffix(".json"), row)
                    records.append(row)
            manifest[split].extend(records)
            status = {
                "phase": "generating",
                "split": split,
                "source_index": source_index + 1,
                "split_source_count": len(sources),
                "generated": {key: len(value) for key, value in manifest.items()},
                "seconds": time.perf_counter() - started,
                "pid": os.getpid(),
            }
            save_json(out / "status.json", status)
            if source_index % 10 == 0:
                print(json.dumps(status), flush=True)
    save_json(out / "manifest.json", manifest)
    save_json(
        out / "status.json",
        {
            "phase": "completed",
            "generated": {key: len(value) for key, value in manifest.items()},
            "seconds": time.perf_counter() - started,
        },
    )
    print(json.dumps({"phase": "completed", "manifest": str(out / "manifest.json")}), flush=True)


if __name__ == "__main__":
    main()
