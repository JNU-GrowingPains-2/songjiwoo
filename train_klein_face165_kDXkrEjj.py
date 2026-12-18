"""klein 하루동화 LoRA 학습 (GPU): 입력 = 사진처럼 바꾼 그림, 정답 = 원래 하루동화 그림.

FLUX.2 klein Base 4B의 트랜스포머에 LoRA(r16)만 학습. 텍스트 인코더·VAE·트랜스포머 원래 가중치는 고정.
계산은 diffusers 0.43.0 공식 예제(train_dreambooth_lora_flux2_klein_img2img.py)와 같은 flow matching:
  x_t = (1-σ)·정답 + σ·노이즈,  목표 = 노이즈 − 정답,  입력 사진 latent는 뒤에 이어 붙임(위치 T=10)
입력·정답을 함께 좌우 반전(50%).

  점검:  /root/dit_env/bin/python scripts/train_klein_lora.py --check
  본학습: /root/dit_env/bin/python scripts/train_klein_lora.py
출력: outputs/klein_lora/<날짜>/ckpt_*/pytorch_lora_weights.safetensors, train_config.json, train_log.csv
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from gen_common import ROOT, env_info
from klein_common import train_prompt

SET = ROOT / "data" / "klein_set"
BASE_REPO = "black-forest-labs/FLUX.2-klein-base-4B"
TARGETS = ["to_k", "to_q", "to_v", "to_out.0", "to_qkv_mlp_proj",
           *[f"single_transformer_blocks.{i}.attn.to_out" for i in range(24)]]


def load_items(exclude: Path) -> list[dict]:
    """exclude: {"all": [정답 파일...], "cond": [cond 파일...]} — 사람이 시트를 보고 뺀 것"""
    ex = json.loads(exclude.read_text(encoding="utf-8")) if exclude.exists() else {"all": [], "cond": []}
    items = []
    for r in csv.DictReader(open(SET / "targets.csv", encoding="utf-8")):
        if r["file"] in ex["all"]:
            continue
        stem = Path(r["file"]).stem
        conds = [p for p in (SET / "cond" / f"{stem}_film.png", SET / "cond" / f"{stem}_phone.png")
                 if p.exists() and p.name not in ex["cond"]]
        if conds:
            items.append({"target": SET / "targets" / r["file"], "conds": conds, "bg": r["bg"]})
    extra = Path("/workspace/Jiwoo/klein_face54_kihrvr0k")
    photos = sorted(extra.rglob("*_photo.png"))
    targets = set(extra.rglob("*_target.png"))
    paired = []
    for photo in photos:
        stem = photo.name.removesuffix("_photo.png")
        target = photo.with_name(stem + "_target.png")
        if target not in targets:
            raise ValueError(f"동화 그림 누락: {photo}")
        paired.append({"target": target, "conds": [photo], "bg": "cream"})
    if len(items) != 111 or len(paired) != 54 or len(targets) != 54:
        raise ValueError(f"짝 수 확인 필요: 기존 {len(items)}, 새 자료 {len(paired)}, 새 그림 {len(targets)}")
    items.extend(paired)
    return items


def to_tensor(p: Path, size: tuple[int, int]) -> torch.Tensor:
    im = Image.open(p).convert("RGB")
    if im.size != size:
        im = im.resize(size, Image.LANCZOS)
    return torch.from_numpy(np.asarray(im, dtype=np.float32) / 127.5 - 1.0).permute(2, 0, 1)[None]


@torch.no_grad()
def encode_all(vae, items: list[dict], device, dtype) -> None:
    from diffusers import Flux2KleinPipeline as P
    mean = vae.bn.running_mean.view(1, -1, 1, 1).to(device, dtype)
    std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).to(device, dtype)

    def enc(x: torch.Tensor) -> torch.Tensor:
        z = vae.encode(x.to(device, dtype)).latent_dist.mode()
        return ((P._patchify_latents(z) - mean) / std).float().cpu()

    for it in items:
        size = Image.open(it["target"]).size
        t = to_tensor(it["target"], size)
        it["z"] = [enc(t), enc(t.flip(-1))]
        it["zc"] = []
        for c in it["conds"]:
            x = to_tensor(c, size)
            it["zc"].append([enc(x), enc(x.flip(-1))])


def step_loss(transformer, z: torch.Tensor, zc: torch.Tensor, embeds: torch.Tensor, txt_ids: torch.Tensor, sigma: float,
              noise: torch.Tensor, dtype) -> torch.Tensor:
    from diffusers import Flux2KleinPipeline as P
    dev = z.device
    noisy = (1.0 - sigma) * z + sigma * noise
    ids, ids_c = P._prepare_latent_ids(z).to(dev), P._prepare_image_ids([zc]).to(dev)
    n = z.shape[2] * z.shape[3]
    hidden = torch.cat([P._pack_latents(noisy), P._pack_latents(zc)], dim=1).to(dtype)
    with torch.autocast(dev.type, dtype=dtype, enabled=dtype != torch.float32):
        pred = transformer(hidden_states=hidden, timestep=torch.tensor([sigma], device=dev, dtype=dtype), guidance=None,
                           encoder_hidden_states=embeds.to(dtype), txt_ids=txt_ids, img_ids=torch.cat([ids, ids_c], dim=1),
                           return_dict=False)[0]
    target = P._pack_latents(noise - z)
    return ((pred[:, :n].float() - target.float()) ** 2).mean()


def add_lora(transformer, rank: int) -> list[torch.nn.Parameter]:
    from peft import LoraConfig
    transformer.requires_grad_(False)
    transformer.add_adapter(LoraConfig(r=rank, lora_alpha=rank, init_lora_weights="gaussian", target_modules=TARGETS))
    params = []
    for n, p in transformer.named_parameters():
        assert p.requires_grad == ("lora_" in n), f"학습 대상이 잘못됨: {n}"
        if p.requires_grad:
            p.data = p.data.float()
            params.append(p)
    return params


def save_lora(transformer, out: Path) -> None:
    from diffusers import Flux2KleinPipeline
    from peft.utils import get_peft_model_state_dict
    out.mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().float().cpu().contiguous() for k, v in get_peft_model_state_dict(transformer).items()}
    Flux2KleinPipeline.save_lora_weights(str(out), transformer_lora_layers=sd)


def train(transformer, params, items, embeds, txt_ids, out: Path, a, device, dtype) -> list[dict]:
    rng, gen = random.Random(a.seed), torch.Generator("cpu").manual_seed(a.seed)
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.999), weight_decay=1e-4)
    transformer.train()
    log, t0, order, acc = [], time.time(), [], []
    for step in range(1, a.steps + 1):
        for g in opt.param_groups:
            g["lr"] = a.lr * min(1.0, step / max(1, a.warmup))
        for _ in range(a.accum):
            if not order:                                  # 정답 그림을 고르게 한 바퀴씩
                order = list(range(len(items)))
                rng.shuffle(order)
            it = items[order.pop()]
            f, c = int(rng.random() < 0.5), rng.randrange(len(it["zc"]))
            z, zc = it["z"][f].to(device), it["zc"][c][f].to(device)
            u = 1 / (1 + math.exp(-rng.gauss(0, 1)))
            sigma = a.shift * u / (1 + (a.shift - 1) * u)  # 노이즈가 많은 쪽을 조금 더 연습 (그림체·구도가 정해지는 구간)
            noise = torch.randn(z.shape, generator=gen).to(device)
            loss = step_loss(transformer, z, zc, embeds[it["bg"]].to(device), txt_ids.to(device), sigma, noise, dtype)
            (loss / a.accum).backward()
            acc.append(loss.item())
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step % a.log_every == 0 or step == a.steps:
            log.append({"step": step, "loss": round(float(np.mean(acc)), 5), "sec": round(time.time() - t0, 1)})
            print(f"  step {step}/{a.steps} loss {log[-1]['loss']} ({log[-1]['sec']}s)", flush=True)
            assert np.isfinite(log[-1]["loss"]), "loss가 숫자가 아님"
            acc = []
        if step % a.save_every == 0 or step == a.steps:
            save_lora(transformer, out / f"ckpt_{step}")
    return log


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--shift", type=float, default=2.0)
    ap.add_argument("--save-every", type=int, default=300)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--exclude", default=str(ROOT / "configs" / "klein_pairs_exclude.json"))
    ap.add_argument("--check", action="store_true", help="8장·10스텝으로 동작만 확인")
    a = ap.parse_args()
    if a.check:
        a.steps, a.save_every, a.log_every, a.warmup = 10, 10, 5, 1

    from diffusers import AutoencoderKLFlux2, Flux2KleinPipeline, Flux2Transformer2DModel
    device, dtype = torch.device("cuda"), torch.bfloat16
    items = load_items(Path(a.exclude))
    if a.check:
        items = items[:8]
    assert items, "학습 짝이 없음 → klein_make_pairs.py 먼저"
    out = ROOT / "outputs" / "klein_lora" / (datetime.now().strftime("%Y%m%d_%H%M%S") + ("_check" if a.check else ""))
    out.mkdir(parents=True)
    print(f"시작: {out.name} | 정답 {len(items)}장, 입력 {sum(len(i['conds']) for i in items)}장", flush=True)

    pipe = Flux2KleinPipeline.from_pretrained(BASE_REPO, transformer=None, vae=None, torch_dtype=dtype).to(device)
    embeds = {}
    with torch.no_grad():
        for bg in ("scene", "cream"):
            e, txt_ids = pipe.encode_prompt(prompt=train_prompt(bg), device=device)
            embeds[bg], txt_ids = e.float().cpu(), txt_ids.cpu()
    del pipe
    gc.collect(); torch.cuda.empty_cache()
    print("글 변환 완료", flush=True)

    vae = AutoencoderKLFlux2.from_pretrained(BASE_REPO, subfolder="vae", torch_dtype=dtype).to(device)
    encode_all(vae, items, device, dtype)
    del vae
    gc.collect(); torch.cuda.empty_cache()
    print("그림 변환 완료", flush=True)

    transformer = Flux2Transformer2DModel.from_pretrained(BASE_REPO, subfolder="transformer", torch_dtype=dtype).to(device)
    params = add_lora(transformer, a.rank)
    transformer.enable_gradient_checkpointing()
    before = [p.detach().clone().cpu() for p in params]
    print(f"LoRA 텐서 {len(params)}개, 숫자 {sum(p.numel() for p in params):,}개", flush=True)
    log = train(transformer, params, items, embeds, txt_ids, out, a, device, dtype)
    changed = sum(int(not torch.equal(b, p.detach().cpu())) for b, p in zip(before, params))
    peak = torch.cuda.max_memory_allocated() / 1e9
    rec = {"base": BASE_REPO, "args": vars(a), "targets": len(items), "conds": sum(len(i["conds"]) for i in items),
           "lora_tensors": len(params), "changed_tensors": changed, "gpu_peak_gb": round(peak, 1),
           "prompts": {b: train_prompt(b) for b in embeds}, "env": env_info()}
    (out / "train_config.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(out / "train_log.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["step", "loss", "sec"])
        w.writeheader(); w.writerows(log)
    assert changed == len(params), f"바뀌지 않은 LoRA 텐서가 있음: {changed}/{len(params)}"
    print(f"학습 완료: {out} (LoRA {changed}/{len(params)} 변경, GPU 최대 {peak:.1f}GB)")


if __name__ == "__main__":
    main()
