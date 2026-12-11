"""Writes notebooks/oda3d_product_colab.ipynb: a free Colab T4 as the 3D shape worker for product links.

    python build_product_notebook.py

The notebook runs Hunyuan3D-2 (shape) behind a small Gradio app with a public share link. Paste that link into
the web app (⚙ 3D servisleri -> Colab bağlantısı) or set ODA3D_COLAB_URL; the server then sends each product
cut-out there (no daily quota) and textures/scales the returned shape itself.
"""

import json
from pathlib import Path

CELLS = [
    ("markdown", """# Oda3D: ürün 3D işçisi (ücretsiz Colab GPU)

1. Menü **Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU**.
2. Hücreleri sırayla çalıştır (ilk kurulum ~3-5 dk, model indirme ~2 dk).
3. Son hücre `https://xxxx.gradio.live` linki yazar: Oda3D'de **⚙ 3D servisleri ve yer imi → Colab bağlantısı**
   alanına yapıştır ve kaydet. Bu sekme açık kaldıkça linkten eklenen ürünlerin 3D şekli burada üretilir.

Model: Tencent Hunyuan3D-2 (şekil). Doku ve gerçek ölçüye getirme Oda3D sunucusunda yapılır."""),
    ("code", """!nvidia-smi --query-gpu=name,memory.total --format=csv
!git clone -q https://github.com/Tencent/Hunyuan3D-2.git /content/Hunyuan3D-2
%cd /content/Hunyuan3D-2
!pip -q install --no-deps -e .
!pip -q install diffusers einops omegaconf accelerate pymeshlab pygltflib trimesh "gradio>=4" """),
    ("code", """import torch, time, uuid
from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline, FloaterRemover, DegenerateFaceRemover

pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
    'tencent/Hunyuan3D-2', subfolder='hunyuan3d-dit-v2-0', use_safetensors=True, device='cuda')
try:
    pipe.enable_flashvdm()
except Exception as e:
    print('flashvdm yok:', e)
print('model hazır')"""),
    ("code", """import gradio as gr
from PIL import Image

def shape(image_path):
    t = time.time()
    img = Image.open(image_path).convert('RGBA')   # Oda3D sends a clean RGBA cut-out
    with torch.inference_mode():
        mesh = pipe(image=img, num_inference_steps=30, octree_resolution=256, num_chunks=40000,
                    generator=torch.manual_seed(1234), output_type='trimesh')[0]
    mesh = DegenerateFaceRemover()(FloaterRemover()(mesh))
    out = f'/content/shape_{uuid.uuid4().hex[:8]}.glb'
    mesh.export(out)
    print(f'{len(mesh.faces)} üçgen, {time.time() - t:.1f} sn')
    return out

demo = gr.Interface(shape, gr.Image(type='filepath', image_mode='RGBA'), gr.File(), api_name='shape',
                    title='Oda3D ürün 3D işçisi')
demo.queue(max_size=8).launch(share=True, debug=False)"""),
]


def main():
    nb = {"cells": [], "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                    "kernelspec": {"display_name": "Python 3", "name": "python3"}},
          "nbformat": 4, "nbformat_minor": 0}
    for kind, src in CELLS:
        cell = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == "code":
            cell.update({"execution_count": None, "outputs": []})
        nb["cells"].append(cell)
    out = Path(__file__).resolve().parents[1] / "notebooks" / "oda3d_product_colab.ipynb"
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
    print(out)


if __name__ == "__main__":
    main()
