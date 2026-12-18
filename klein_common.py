"""klein 공통: 학습과 생성이 같은 지시문을 쓰도록 한 곳에 둔다.

원칙(2026-11-25 사용자): 아이의 특징(머리색, 얼굴형, 표정, 국적, 물건 이름)은 글에 적지 않는다. 사진에서 가져온다.
화풍 문구는 하루동화 서비스의 고정 문구(_IMAGE_STYLE)를 바탕으로 한다.
"""
TRIGGER = "harudonghwa style"
BASE = (f"Redraw this photo as a warm children's picture book illustration in {TRIGGER}: soft colored-pencil and watercolor, "
        "gentle natural light, cream and sand tones, cozy and reassuring mood. Keep every person exactly as in the photo: the same "
        "face shape, facial features, expression, hairstyle, hair color and shade, skin tone, clothes and worn items. Do not add "
        "anything that is not in the photo. Fully hand-drawn, never photorealistic. "
        "Absolutely no text, letters, numbers, or logos anywhere in the image.")
BG = {"scene": " Keep the same composition and background as the photo.",
      "cream": " Plain warm cream background, nothing else."}


def train_prompt(bg: str) -> str:
    return BASE + BG[bg]


def infer_prompt(pose: str, gender: str, age: int) -> str:
    g = {"male": "boy", "female": "girl"}[gender]
    return f"{BASE} {pose}.{BG['cream']}\n\nChild: {age}-year-old {g}. Keep proportions natural for the age."
