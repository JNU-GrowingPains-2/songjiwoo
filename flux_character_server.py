"""하루동화 백엔드용 FLUX 캐릭터 서버: 아이 사진 1장을 받으면 등록용 전신 캐릭터 JPEG 1장을 돌려준다.

모델은 켤 때 한 번만 불러 두고 요청을 기다린다(요청마다 다시 불러오지 않음). 한 번에 한 장씩 그린다.
받은 사진과 만든 그림은 디스크에 저장하지 않는다.

주소
  GET  /health     → {"status": "ok", ...}   (토큰 필요 없음, 모델 이름만 알려 줌)
  POST /character?gender=girl|boy&age=0~12&prompt=codex|v6|v3|v2|v1  (모두 선택. 성별·나이는 백엔드의 아이 프로필 값, 지시문 기본은 --default-prompt)
                   → 몸통 = 사진 파일 그대로(JPG/PNG/WEBP), 헤더 Authorization: Bearer <토큰>
                     성공: 200, image/jpeg, 헤더 X-Flux-Model / X-Flux-Lora / X-Flux-Settings / X-Flux-Prompt / X-Flux-Seconds
                     실패: 401(토큰), 400(사진 아님), 413(너무 큼), 500(생성 실패) + JSON {"error": ...}

실행 (RunPod 웹 터미널에서, 보이는 곳에서 켠다)
  export FLUX_CHARACTER_TOKEN='직접 정한 긴 비밀값'
  export HF_HOME=/root/hf_dit
  /root/dit_env/bin/python scripts/flux_character_server.py --port 8000
  끌 때: Ctrl+C

노트북 점검 (GPU 없이, 진짜 그림 아님): py -3 scripts/flux_character_server.py --fake
"""
from __future__ import annotations

import argparse
import hmac
import json
import os
import signal
import sys
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from urllib.parse import parse_qs, urlparse

from PIL import Image, ImageOps

BASE_MODEL = "black-forest-labs/FLUX.2-klein-base-4B"
# 최종 LoRA (RunPod 원본: outputs/klein_lora/20261125_034741/ckpt_1200, sha256 앞 16자리 55ab6c2f11ec1ac0)
DEFAULT_LORA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "final_lora_ckpt1200.safetensors")
# 확인한 전신 생성 설정 (make_character.py 와 같음)
SIZE = (832, 1216)
STEPS = 20
GUIDANCE = 2.0
LORA_SCALE = 1.0
SEED = 1234
INPUT_MAX_SIDE = 768  # dit_test.py 평가 때와 같은 입력 크기
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
# 등록용 지시문. 학습·평가 지시문("원래 옷·착용물 유지")과 달리 모자를 벗기고 복장을 통일한다.
# v1(2026-11-28): 머리 모양·길이 유지 문구가 없고 성별·나이를 몰라서 양 갈래 머리 아이가 짧은 머리 남자아이로 나옴
#                 → v2: 사진과 같은 머리 모양 유지(구체 묘사는 쓰지 않음), 모자류만 벗김, 백엔드의 성별·나이 사용, 로고 금지
# v3(2026-11-28): LoRA 학습 지시문(klein_common.train_prompt/infer_prompt)과 v1·v2가 크게 달라 닮음이 약했던 것으로 추정
#                 → 학습 문장을 그대로 두고 '옷·착용물 유지' 부분만 등록용(안경 유지·모자류만 벗김·복장 통일)으로 바꿈
# codex(2026-11-28 19:15, Codex): make_character.py 현재 등록 기본값. N05 모자 제거 확인. 팀 기본값 → 비교 전 기본
# v6: 기존 검증용 전신 문구(klein_common.infer_prompt). 옷·착용물 유지라 모자가 남음. 비교 기준용
# 비교(A=v6 / B=codex / C=v3) 후 서버를 켤 때 --default-prompt 로 최종값을 고른다(CLAUDE_FLUX_HANDOFF.md)
DEFAULT_PROMPT = "cp"  # 최종 결정(2026-11-28): cp = '얼굴 · 복장 통일' (1024×1024 얼굴 그림 + 성별·나이)
PROMPT_CODEX = ("Redraw this one child in harudonghwa style, soft colored pencil and watercolor. "
                "Preserve face shape, eyes, eyebrows, skin tone, visible hair color and texture, "
                "and any eyeglasses worn in the photo. "
                "Plain ivory tee, navy trousers, grey sneakers. Front-facing standing full body, "
                "head and both shoes visible, plain warm cream background, natural proportions, no lettering. "
                "Remove any hat or other headwear completely. Show the entire uncovered crown with natural "
                "hair continuing the visible hairline, color and texture. No headwear.")
# klein_common.BASE 원문 (학습 문장)
TRAIN_BASE = ("Redraw this photo as a warm children's picture book illustration in harudonghwa style: soft colored-pencil "
              "and watercolor, gentle natural light, cream and sand tones, cozy and reassuring mood. Keep every person "
              "exactly as in the photo: the same face shape, facial features, expression, hairstyle, hair color and shade, "
              "skin tone, clothes and worn items. Do not add anything that is not in the photo. Fully hand-drawn, never "
              "photorealistic. Absolutely no text, letters, numbers, or logos anywhere in the image.")
PROMPT_V1 =("Redraw the one child in harudonghwa style, a warm colored-pencil and watercolor picture book. "
             "Preserve their recognizable face shape, eye shape, skin tone, hair texture and any eyeglasses. "
             "Bare head, no hat. Dress the child in a plain ivory tee, navy trousers and grey sneakers. "
             "One standing front-facing full body character, head and both shoes visible on a plain cream background. "
             "Natural proportions, no lettering.")
GENDER_WORDS = {"girl": "girl", "boy": "boy"}


# klein_common.py 의 학습 문장(BASE)에서 '옷·착용물 유지'와 '아무것도 더하지 말 것'만 등록용으로 바꾼 것
TRAIN_STYLE = ("Redraw this photo as a warm children's picture book illustration in harudonghwa style: soft colored-pencil "
               "and watercolor, gentle natural light, cream and sand tones, cozy and reassuring mood. ")
V3_KEEP = ("Keep every person exactly as in the photo: the same face shape, facial features, expression, hairstyle, hair "
           "color and shade, skin tone and eyeglasses. Remove only hats and caps so the hair shows. Dress the child in a "
           "plain ivory tee, navy trousers and grey sneakers. Apart from these clothes, do not add anything that is not in "
           "the photo. Fully hand-drawn, never photorealistic. "
           "Absolutely no text, letters, numbers, or logos anywhere in the image.")
V3_POSE = " Full body picture of this one child, standing and facing forward, gentle smile. Plain warm cream background, nothing else."
# 얼굴 그림(2026-11-28): 전신은 LoRA가 덜 배워 그림체가 평평하고 몸을 지어냄 → 최종 검증(final16)과 같은 얼굴~어깨 1024
#   cp  = codex 문구를 얼굴~어깨 구도로 + 성별·나이
#   v6p = 0609 등 최종 검증 문구(v6 portrait)에서 '착용물 유지'만 '사진 속 안경만 유지, 모자류 제거'로 + 성별·나이
PORTRAIT_POSE = "Head and shoulders portrait of this one child, facing forward"
PROMPT_CP = ("Redraw this one child in harudonghwa style, soft colored pencil and watercolor. "
             "Preserve face shape, eyes, eyebrows, skin tone, visible hair color and texture, "
             "and any eyeglasses worn in the photo. "
             f"Plain ivory tee. {PORTRAIT_POSE}, plain warm cream background, natural proportions, no lettering. "
             "Remove any hat or other headwear completely. Show the entire uncovered crown with natural "
             "hair continuing the visible hairline, color and texture. No headwear.")
TRAIN_BASE_NO_HAT = TRAIN_BASE.replace(
    "skin tone, clothes and worn items. Do not add anything that is not in the photo.",
    "skin tone, clothes, and any eyeglasses worn in the photo. Remove any hat or other headwear completely and show "
    "natural hair continuing the visible hairline. Do not add anything else that is not in the photo.")
# 전신 개선 시험(2026-11-29): 얼굴 그림 기준 동화는 바지·신발이 장마다 바뀜 → 전신 기준이 옷 일관성에 유리.
#   cf  = codex 전신 문구 + 성별·나이 (dayeah 남아화·체형 문제 대응)
#   cfh = cf 를 1024×1536 으로 크게 (얼굴이 커져 닮음·질감 개선 기대)
PROMPT_VERSIONS = ("v1", "v2", "v3", "v6", "codex", "cp", "v6p", "cf", "cfh")
TASK_SIZE = {"full": SIZE, "portrait": (1024, 1024), "full_hi": (1024, 1536)}
PROMPT_TASK = {"cp": "portrait", "v6p": "portrait", "cfh": "full_hi"}  # 나머지는 전신 832×1216


def child_line(gender: str | None, age: int | None) -> str:
    """dit_test v6 / klein_common.infer_prompt 와 같은 끝 문장. 성별·나이를 모르면 넣지 않는다."""
    if gender in GENDER_WORDS and age is not None:
        return f"\n\nChild: {age}-year-old {GENDER_WORDS[gender]}. Keep proportions natural for the age."
    return ""


def build_prompt(version: str, gender: str | None, age: int | None) -> str:
    if version == "codex":
        return PROMPT_CODEX
    if version == "cp":
        return PROMPT_CP + child_line(gender, age)
    if version in ("cf", "cfh"):
        return PROMPT_CODEX + child_line(gender, age)
    if version == "v6p":
        return TRAIN_BASE_NO_HAT + f" {PORTRAIT_POSE}. Plain warm cream background, nothing else." + child_line(gender, age)
    if version == "v6":  # klein_common.infer_prompt(pose, ...) 와 같은 모양
        return (TRAIN_BASE + " Full body picture of this one child, standing and facing forward."
                + " Plain warm cream background, nothing else." + child_line(gender, age))
    if version == "v1":
        return PROMPT_V1
    if version == "v3":
        return TRAIN_STYLE + V3_KEEP + V3_POSE + child_line(gender, age)
    return build_prompt_v2(gender, age)


def build_prompt_v2(gender: str | None, age: int | None) -> str:
    who = ""
    if gender in GENDER_WORDS and age is not None:
        who = f"The child is a {age}-year-old {GENDER_WORDS[gender]}. "
    elif gender in GENDER_WORDS:
        who = f"The child is a {GENDER_WORDS[gender]}. "
    return ("Redraw the one child from the photo in harudonghwa style, a warm colored-pencil and watercolor picture book. "
            + who +
            "Keep this child's own identity from the photo: the same face shape, eye shape, eyebrows, nose, mouth and skin "
            "tone, and exactly the same hairstyle, hair length, bangs and parting as in the photo, including any ponytails, "
            "pigtails or braids with their hair ties. Keep any eyeglasses. Remove only hats, caps, beanies and sports "
            "headbands so the hair is visible. Dress the child in a plain ivory tee with no logo, print or text, navy "
            "trousers and grey sneakers. One standing front-facing full body character, head and both shoes visible on a "
            "plain cream background. Natural body proportions for the child's age, no lettering.")


def log(message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def prepare_photo(data: bytes) -> Image.Image:
    with Image.open(BytesIO(data)) as im:
        photo = ImageOps.exif_transpose(im).convert("RGB")
    scale = INPUT_MAX_SIDE / max(photo.size)
    if scale < 1:
        photo = photo.resize((round(photo.width * scale), round(photo.height * scale)), Image.LANCZOS)
    return photo


class FluxCharacter:
    def __init__(self, lora_path: str):
        import torch
        from diffusers import Flux2KleinPipeline
        from huggingface_hub import snapshot_download

        if not os.path.isfile(lora_path):
            raise SystemExit(f"LoRA 파일이 없어요: {lora_path}")
        self.torch = torch
        started = time.monotonic()
        model_dir = snapshot_download(BASE_MODEL, allow_patterns=[
            "model_index.json", "scheduler/*", "tokenizer/*", "text_encoder/*", "transformer/*", "vae/*"])
        pipe = Flux2KleinPipeline.from_pretrained(model_dir, torch_dtype=torch.bfloat16)
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        if vram >= 20:
            pipe.to("cuda")
        else:
            pipe.enable_model_cpu_offload()
        pipe.load_lora_weights(os.path.dirname(lora_path), weight_name=os.path.basename(lora_path), adapter_name="face")
        pipe.set_adapters("face", adapter_weights=LORA_SCALE)
        pipe.set_progress_bar_config(disable=True)
        self.pipe = pipe
        self.model = BASE_MODEL
        self.lora = lora_path
        log(f"모델 준비 완료 ({time.monotonic() - started:.0f}초, GPU {torch.cuda.get_device_name(0)} {vram:.0f}GB)")

    def draw(self, photo: Image.Image, prompt: str, size: tuple[int, int] = SIZE) -> Image.Image:
        generator = self.torch.Generator("cpu").manual_seed(SEED)
        with self.torch.inference_mode():
            return self.pipe(image=[photo], prompt=prompt, width=size[0], height=size[1],
                             num_inference_steps=STEPS, guidance_scale=GUIDANCE, generator=generator).images[0]


class FakeCharacter:
    """GPU 없이 연결만 시험한다. 사진을 크림색 바탕 832x1216 에 올려 돌려준다(진짜 캐릭터 아님)."""

    model = "FAKE (no FLUX)"
    lora = "FAKE (no LoRA)"

    def draw(self, photo: Image.Image, prompt: str, size: tuple[int, int] = SIZE) -> Image.Image:
        canvas = Image.new("RGB", size, (250, 245, 230))
        photo = ImageOps.contain(photo, size)
        canvas.paste(photo, ((size[0] - photo.width) // 2, (size[1] - photo.height) // 2))
        return canvas


def make_handler(drawer, token: str, default_prompt: str = DEFAULT_PROMPT):
    lock = threading.Lock()
    def settings(size: tuple[int, int]) -> str:
        return f"{size[0]}x{size[1]} steps={STEPS} guidance={GUIDANCE} lora_scale={LORA_SCALE} seed={SEED}"

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # 기본 접속 기록 대신 아래 log() 한 줄만 남긴다
            pass

        def _json(self, code: int, body: dict) -> None:
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if urlparse(self.path).path != "/health":
                return self._json(404, {"error": "not found"})
            self._json(200, {"status": "ok", "model": drawer.model, "lora": drawer.lora,
                             "default_prompt": default_prompt, "busy": lock.locked()})

        def do_POST(self):
            url = urlparse(self.path)
            if url.path != "/character":
                return self._json(404, {"error": "not found"})
            query = parse_qs(url.query)
            gender = (query.get("gender") or [None])[0]
            age_text = (query.get("age") or [""])[0]
            age = int(age_text) if age_text.isdigit() and int(age_text) <= 12 else None
            version = (query.get("prompt") or [default_prompt])[0]
            if version not in PROMPT_VERSIONS:
                version = default_prompt
            prompt = build_prompt(version, gender, age)
            out_size = TASK_SIZE[PROMPT_TASK.get(version, "full")]
            size = int(self.headers.get("Content-Length") or 0)
            if size <= 0 or size > MAX_UPLOAD_BYTES:
                log(f"거절: 사진 크기 {size} bytes")
                self.close_connection = True
                return self._json(413, {"error": "photo size must be 1 byte to 15MB"})
            # 몸통을 먼저 다 받아야 보내는 쪽이 '연결 끊김' 대신 아래 응답 코드를 받는다
            data = self.rfile.read(size)
            sent = self.headers.get("Authorization", "")
            if not hmac.compare_digest(sent.encode(), f"Bearer {token}".encode()):
                log("거절: 토큰이 맞지 않음")
                return self._json(401, {"error": "invalid token"})
            try:
                photo = prepare_photo(data)
            except Exception:
                log("거절: 사진으로 읽을 수 없음")
                return self._json(400, {"error": "not an image"})
            started = time.monotonic()
            try:
                with lock:
                    image = drawer.draw(photo, prompt, out_size)
                out = BytesIO()
                image.convert("RGB").save(out, format="JPEG", quality=95)
            except Exception as error:
                log(f"생성 실패: {type(error).__name__}: {error}")
                return self._json(500, {"error": f"generation failed: {type(error).__name__}"})
            seconds = time.monotonic() - started
            body = out.getvalue()
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Flux-Model", drawer.model)
            self.send_header("X-Flux-Lora", drawer.lora)
            self.send_header("X-Flux-Settings", settings(out_size))
            # 성별·나이가 실제 지시문에 들어갔는지만 기록한다(codex·v1 은 쓰지 않음)
            used = "Child:" in prompt or "The child is a" in prompt
            who = f"gender={gender} age={age}" if used else "gender/age not used"
            self.send_header("X-Flux-Prompt", f"register_{version} {who}")
            self.send_header("X-Flux-Seconds", f"{seconds:.1f}")
            self.end_headers()
            self.wfile.write(body)
            log(f"캐릭터 완성: {version} {out_size[0]}x{out_size[1]},입력 {photo.width}x{photo.height}, {who}, {seconds:.1f}초")

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--lora", default=DEFAULT_LORA)
    ap.add_argument("--fake", action="store_true", help="GPU 없이 연결만 시험 (진짜 그림 아님)")
    ap.add_argument("--default-prompt", default=DEFAULT_PROMPT, choices=PROMPT_VERSIONS,
                    help="백엔드가 prompt 를 안 보낼 때 쓰는 등록 지시문")
    args = ap.parse_args()

    token = os.environ.get("FLUX_CHARACTER_TOKEN", "")
    if len(token) < 16:
        sys.exit("환경변수 FLUX_CHARACTER_TOKEN 을 16자 이상으로 정해 주세요. (코드·로그에 남기지 않음)")
    drawer = FakeCharacter() if args.fake else FluxCharacter(args.lora)
    # 모델 라이브러리가 Ctrl+C 처리를 가로채는 경우가 있어(2026-11-28 RunPod에서 안 꺼짐) 기본 동작으로 되돌린다
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(drawer, token, args.default_prompt))
    log(f"대기 중: http://{args.host}:{args.port}  모델={drawer.model}  LoRA={drawer.lora}  "
        f"기본 지시문={args.default_prompt}  (끄기: Ctrl+C)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        log("종료")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
