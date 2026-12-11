"""Shape from one product cut-out on this computer's GPU (Hunyuan3D-2mini turbo, child process).

    python -m oda3d.product.local_gen input.png out.glb

Fits a 4 GB GPU: the image encoder, the diffusion transformer and the shape decoder are moved to the GPU one
after another (CPU offload), 5 flow-matching steps (turbo), FlashVDM decoding at octree 256.
"""

from __future__ import annotations

import os
import sys
import time


def _remap_dino(sd: dict) -> dict:
    """Checkpoint written with transformers 4.x DINOv2 names -> 5.x names (q/k/v/o_proj, SwiGLU gate/up/down)."""
    import re

    out = {}
    for k, v in sd.items():
        k2 = re.sub(r"attention\.attention\.(query|key|value)\.",
                    lambda m: f"attention.{m.group(1)[0]}_proj.", k)
        k2 = k2.replace("attention.output.dense.", "attention.o_proj.")
        if ".mlp.weights_in." in k2:  # fused [gate; up] -> two layers
            a, b = v.chunk(2, dim=0)
            out[k2.replace("weights_in", "gate_proj")] = a.contiguous()
            out[k2.replace("weights_in", "up_proj")] = b.contiguous()
            continue
        out[k2.replace(".mlp.weights_out.", ".mlp.down_proj.")] = v
    return out


def load_pipeline(cls, ckpt_path: str, config_path: str, dtype):
    """hy3dgen's from_single_file, with the image encoder keys adapted to the installed transformers."""
    import safetensors.torch
    import yaml
    from hy3dgen.shapegen.pipelines import instantiate_from_config

    config = yaml.safe_load(open(config_path))
    parts: dict = {}
    for key, value in safetensors.torch.load_file(ckpt_path, device="cpu").items():
        name = key.split(".")[0]
        parts.setdefault(name, {})[key[len(name) + 1:]] = value
    model = instantiate_from_config(config["model"])
    model.load_state_dict(parts["model"])
    vae = instantiate_from_config(config["vae"])
    vae.load_state_dict(parts["vae"], strict=False)
    cond = instantiate_from_config(config["conditioner"])
    if "conditioner" in parts:
        sd = parts["conditioner"]
        try:
            cond.load_state_dict(sd)
        except RuntimeError:
            cond.load_state_dict(_remap_dino(sd))
    return cls(vae=vae, model=model, scheduler=instantiate_from_config(config["scheduler"]), conditioner=cond,
               image_processor=instantiate_from_config(config["image_processor"]), device="cpu", dtype=dtype)


def main(argv=None) -> None:
    import torch
    from PIL import Image

    argv = argv or sys.argv[1:]
    src, dst = argv[0], argv[1]
    t = time.time()
    from huggingface_hub import hf_hub_download
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

    # the exact files (from_pretrained would fetch the whole folder, incl. a 3.8 GB duplicate .ckpt)
    repo, sub = "tencent/Hunyuan3D-2mini", "hunyuan3d-dit-v2-mini-turbo"
    ckpt = hf_hub_download(repo, f"{sub}/model.fp16.safetensors")
    cfg = hf_hub_download(repo, f"{sub}/config.yaml")
    small = torch.cuda.get_device_properties(0).total_memory < 10e9
    dtype = torch.float16 if os.environ.get("ODA3D_LOCAL_FP32") != "1" else torch.float32
    pipe = load_pipeline(Hunyuan3DDiTFlowMatchingPipeline, ckpt, cfg, dtype)
    try:  # FlashVDM: the turbo VAE (cached next to the DiT) decodes the shape ~10x faster
        from hy3dgen.shapegen.models.autoencoders import ShapeVAE

        vsub = "hunyuan3d-vae-v2-mini-turbo"
        vae = ShapeVAE.from_single_file(hf_hub_download(repo, f"{vsub}/model.fp16.safetensors"),
                                        hf_hub_download(repo, f"{vsub}/config.yaml"),
                                        device="cpu", dtype=dtype, use_safetensors=True)
        pipe.vae = vae
        pipe.vae.enable_flashvdm_decoder(enabled=True, adaptive_kv_selection=True, topk_mode="mean", mc_algo="mc")
    except Exception as exc:
        print("flashvdm:", exc)
    if small:  # one module on the GPU at a time (conditioner -> DiT -> VAE)
        pipe.components = {"conditioner": pipe.conditioner, "model": pipe.model, "vae": pipe.vae}
        pipe._exclude_from_cpu_offload = []
        pipe.enable_model_cpu_offload()
        pipe.device = torch.device("cuda")  # latents/timesteps live on the GPU; the hooks move each module there
    else:
        pipe.to("cuda")
    img = Image.open(src).convert("RGBA")
    with torch.inference_mode():
        mesh = pipe(image=img, num_inference_steps=5, octree_resolution=256, num_chunks=8000 if small else 40000,
                    generator=torch.manual_seed(1234), output_type="trimesh")[0]
    mesh.export(dst)
    print(f"ok {len(mesh.faces)} faces {time.time() - t:.1f}s")


if __name__ == "__main__":
    main()
