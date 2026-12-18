"""3~5단계 공통: 설정 읽기, 모델 받기, 파이프라인 만들기, 참고 사진 고르기, 비교 그리드.

GPU 서버에서:
  python scripts/gen_common.py download   # 모델을 HF_HOME(/workspace/hf_cache)에 받기 (한 번만)
  python scripts/gen_common.py check      # 로드 + 1장 생성 점검
torch/diffusers는 함수 안에서만 import → 노트북에서도 --dry-run 점검 가능.
"""
from __future__ import annotations

import csv
import json
import os
import platform
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "configs" / "generation.json"
DEFAULT_DATA = ROOT / "data" / "stage2"


def load_config(path: Path | str = DEFAULT_CONFIG) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------- 모델 받기
def _pick_files(files: list[str], prefix: str, want_fp16: bool) -> list[str]:
    """prefix 폴더의 config류 + 가중치(fp16 safetensors 우선, 없으면 safetensors)."""
    sub = [f for f in files if f.startswith(prefix)]
    keep = [f for f in sub if f.endswith((".json", ".txt"))]
    st = [f for f in sub if f.endswith(".safetensors")]
    fp16 = [f for f in st if ".fp16." in f]
    if want_fp16 and fp16:
        keep += fp16
    else:
        keep += [f for f in st if ".fp16." not in f]
    return keep


def download_models(cfg: dict) -> None:
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    base = cfg["base_model"]
    files = api.list_repo_files(base)
    want = ["model_index.json"]
    for comp in ("scheduler/", "tokenizer/", "feature_extractor/"):
        want += [f for f in files if f.startswith(comp)]
    for comp in ("text_encoder/", "unet/", "vae/"):
        want += _pick_files(files, comp, want_fp16=True)
    ipa = cfg["ip_adapter"]
    ifiles = api.list_repo_files(ipa["repo"])
    iwant = [f"{ipa['subfolder']}/{ipa['weight_name']}"]
    iwant += _pick_files(ifiles, f"{ipa['subfolder']}/{ipa['image_encoder_folder']}/", want_fp16=False)
    for repo, names in ((base, want), (ipa["repo"], iwant)):
        for n in names:
            p = hf_hub_download(repo, n)
            print(f"  ok {repo}/{n} ({os.path.getsize(p) / 1e6:.0f} MB)")
    print("모델 준비 완료. 캐시:", os.environ.get("HF_HOME", "~/.cache/huggingface"))


# ---------------------------------------------------------------- 파이프라인
def build_pipeline(cfg: dict, device: str = "cuda", lora_path: str | None = None, lora_scale: float = 1.0,
                   extra_loras: list[tuple[str, str, float]] | None = None):
    """SD 1.5 + IP-Adapter Plus Face. lora_path(폴더 또는 .safetensors)가 있으면 U-Net LoRA도 붙인다.
    extra_loras = [(경로, 이름, 강도), ...] → 여러 LoRA를 함께 켬 (예: 그림체 LoRA + 얼굴 LoRA)."""
    import torch
    from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline

    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16}.get(cfg.get("dtype"), torch.float32)
    kw = dict(torch_dtype=dtype, safety_checker=None, requires_safety_checker=False)
    try:
        pipe = StableDiffusionPipeline.from_pretrained(cfg["base_model"], variant="fp16", **kw)
    except (OSError, ValueError):
        pipe = StableDiffusionPipeline.from_pretrained(cfg["base_model"], **kw)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, use_karras_sigmas=True)
    ipa = cfg["ip_adapter"]
    pipe.load_ip_adapter(ipa["repo"], subfolder=ipa["subfolder"], weight_name=ipa["weight_name"],
                         image_encoder_folder=ipa["image_encoder_folder"])
    pipe.set_ip_adapter_scale(cfg["ip_adapter_scale"])
    loras = ([(lora_path, "lora", lora_scale)] if lora_path else []) + list(extra_loras or [])
    for path, name, _ in loras:
        p = Path(path)
        if p.is_dir():
            pipe.load_lora_weights(str(p), weight_name="pytorch_lora_weights.safetensors", adapter_name=name)
        else:
            pipe.load_lora_weights(str(p.parent), weight_name=p.name, adapter_name=name)
    if loras:
        pipe.set_adapters([n for _, n, _ in loras], adapter_weights=[s for _, _, s in loras])
    pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def generate(pipe, cfg: dict, ref_img: Image.Image, seed: int, ip_scale: float, prompt: str | None = None,
             negative: str | None = None) -> Image.Image:
    import torch

    pipe.set_ip_adapter_scale(ip_scale)
    g = torch.Generator(device=pipe.device).manual_seed(seed)
    out = pipe(prompt=prompt or cfg["prompt"], negative_prompt=negative or cfg["negative_prompt"], ip_adapter_image=ref_img,
               width=cfg["width"], height=cfg["height"], num_inference_steps=cfg["num_inference_steps"],
               guidance_scale=cfg["guidance_scale"], generator=g)
    return out.images[0]


def env_info() -> dict:
    info = {"python": sys.version.split()[0], "platform": platform.platform()}
    try:
        import diffusers, torch, transformers
        info.update(torch=torch.__version__, cuda=torch.version.cuda, diffusers=diffusers.__version__,
                    transformers=transformers.__version__,
                    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    except ImportError:
        info["torch"] = None
    return info


# ---------------------------------------------------------------- 데이터
def choose_refs(data: Path, split: str) -> list[dict]:
    """인물마다 ref_ok 사진 중 선명도 최고 1장 (동률이면 파일명 순). 3·5단계 공통 규칙."""
    rows = list(csv.DictReader(open(data / "photos.csv", encoding="utf-8-sig")))
    cand = [r for r in rows if r["split"] == split and r["ref_ok"] == "1"]
    cand.sort(key=lambda r: (r["person_id"], -float(r["sharpness"]), r["stem"]))
    best: dict[str, dict] = {}
    for r in cand:
        best.setdefault(r["person_id"], r)
    return list(best.values())


# ---------------------------------------------------------------- 그리드
def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def make_grid(rows: list[tuple[str, list[Image.Image]]], col_titles: list[str], cell: int = 256) -> Image.Image:
    left, top = 150, 40
    W = left + cell * len(col_titles)
    H = top + cell * len(rows)
    sheet = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(sheet)
    f = _font(18)
    for j, t in enumerate(col_titles):
        d.text((left + j * cell + 8, 10), t, fill="black", font=f)
    for i, (label, imgs) in enumerate(rows):
        y = top + i * cell
        d.text((8, y + cell // 2 - 20), label, fill="black", font=f)
        for j, im in enumerate(imgs):
            sheet.paste(im.convert("RGB").resize((cell, cell), Image.LANCZOS), (left + j * cell, y))
    return sheet


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    cfg = load_config()
    if cmd == "download":
        download_models(cfg)
    elif cmd == "check":
        import time
        import torch
        t = time.time()
        pipe = build_pipeline(cfg)
        print("로드", f"{time.time() - t:.0f}s", env_info())
        ref = choose_refs(DEFAULT_DATA, "val")[0]
        img = generate(pipe, cfg, Image.open(DEFAULT_DATA / ref["ref_path"]).convert("RGB"),
                       cfg["seeds"][0], cfg["ip_adapter_scale"])
        out = ROOT / "outputs" / "check.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        img.save(out)
        print(f"점검 OK: {out} / GPU 메모리 최대 {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    else:
        print("사용법: python scripts/gen_common.py [download|check]")
