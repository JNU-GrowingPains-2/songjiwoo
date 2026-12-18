# 하루동화 캐릭터 모델 (1팀 · 방법 ③ 맞춤 화풍 학습 기반 생성)

아이 사진 1장(+ 성별·나이)을 넣으면 하루동화 그림체의 정면 캐릭터 그림 1장을 만든다.

- 기본 모델: [FLUX.2 klein Base 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) (Apache 2.0)
- 직접 학습한 LoRA: `final_lora_ckpt1200.safetensors` (127.5MB, 기본 모델의 약 0.8%)
- 생성 시간: RTX 4090 기준 장당 약 20초

## 요구 사항 (Requirements)

| 항목 | 내용 |
|---|---|
| **GPU** | **NVIDIA GPU(CUDA) 필수.** 학습뿐 아니라 그림 생성(추론)에도 필요하다. GPU가 없으면 서버가 켜지지 않는다 |
| 검증한 GPU | RunPod RTX 4090 (24GB). 메모리가 더 작은 GPU는 자동으로 일부를 CPU로 옮겨 돌리므로 느려진다 |
| 디스크 | 기본 모델이 처음 실행 때 Hugging Face에서 자동 다운로드된다. 여유 공간 15GB 이상 권장 |
| 인터넷 | 첫 실행 때 기본 모델 다운로드에 필요 |
| Python | 3.10 이상 |
| 패키지 | `requirements.txt` (검증 버전: torch 2.8.0+cu129, diffusers 0.43.0, transformers 5.24.0) |

## 파일

| 파일 | 역할 | 그림 생성에 필요 |
|---|---|---|
| `flux_character_server.py` | **실행 코드.** 모델을 한 번 불러 두고 HTTP로 사진을 받아 캐릭터 JPEG를 돌려준다 | O |
| `final_lora_ckpt1200.safetensors` | **직접 학습한 LoRA 가중치**(하루동화 그림체). 100MB가 넘어 **Releases v1.0**에 첨부 | O |
| `requirements.txt` | 설치할 파이썬 패키지 목록 | O |
| `README.md` | 이 설명서 | |
| `train_klein_face165_kDXkrEjj.py` | 최종 LoRA를 만든 학습 코드 (RunPod에서 실행한 원본) | 학습 기록용 |
| `klein_common.py` | 학습 코드가 쓰는 학습 지시문(`train_prompt`) | 학습 기록용 |
| `gen_common.py` | 학습 코드가 쓰는 경로·실행 환경 기록(`ROOT`, `env_info`) | 학습 기록용 |
| `.gitignore` | 사진·비밀값·가중치 파일이 실수로 저장소에 올라가지 않게 막는 설정 | |

## 최종 설정

| 항목 | 값 |
|---|---|
| 출력 | 1024×1024 정면 얼굴~어깨 그림, 크림색 배경 |
| 지시문 | `cp` (얼굴 · 복장 통일): 얼굴형·눈·눈썹·피부색·머리색과 결·안경 유지, 모자 제거, 아이보리 티 + 성별·나이 |
| 생성 | 20단계, guidance 2.0, LoRA 강도 1.0, seed 1234, bfloat16 |
| 입력 | 원본 사진 그대로(자르지 않음), 긴 변 768px로 축소 |

## 실행 (GPU 서버)

```bash
pip install -r requirements.txt
# Releases v1.0에서 final_lora_ckpt1200.safetensors를 받아 flux_character_server.py와 같은 폴더에 둔다

export FLUX_CHARACTER_TOKEN='16자 이상 직접 정한 비밀값'
python flux_character_server.py --port 8000          # 끄기: Ctrl+C
```

- 모델은 켤 때 한 번만 불러 두고 요청을 기다린다. 첫 실행은 기본 모델 다운로드 때문에 오래 걸린다.
- 다운로드 위치를 지정하려면 `export HF_HOME=/경로`. 서버를 다시 켤 때마다 받지 않도록 지워지지 않는 디스크를 권장한다.
- GPU 없이 연결만 시험: `python flux_character_server.py --fake` (진짜 그림이 아닌 자리표시 그림)

## 사용 (백엔드에서 호출)

```bash
curl -X POST "http://<서버주소>:8000/character?gender=girl&age=6" \
  -H "Authorization: Bearer $FLUX_CHARACTER_TOKEN" \
  --data-binary @photo.jpg -o character.jpg
```

- 요청 몸통: 사진 파일 그대로 (JPG/PNG/WEBP)
- `gender`: `girl` 또는 `boy`, `age`: 0~12 (둘 다 생략 가능)
- 응답: 성공 시 200 + JPEG 그림
- `GET /health`: 서버 상태 확인
- 한 번에 한 장씩 그린다. 받은 사진과 만든 그림은 서버 디스크에 저장하지 않는다.

## 학습 요약

- 데이터: 직접 만든 사진–그림 짝 165쌍
  - 111쌍: 하루동화 삽화(정답)를 FLUX.2 klein 4B로 실사 사진처럼 바꾼 입력, 사람이 검토해 선별
  - 54쌍: 가상 아이 49명의 사진–그림 짝 + 각도 변형 5쌍
  - 실제 아이 사진은 학습에 쓰지 않음(평가에만 사용)
- 방법: 기본 모델은 고정하고 LoRA만 학습 (rank 32, 1,200스텝, 한 번에 2쌍, lr 1e-4, 좌우 반전 50%)
- GPU: RunPod RTX 4090

최종 LoRA를 만든 실행 명령 (코드 기본값은 rank 16·shift 2라서 옵션으로 바꿨다):

```bash
python train_klein_face165_kDXkrEjj.py --shift 1.0 --rank 32 --steps 1200 --save-every 600
```

학습 데이터와 평가용 사진은 개인정보·이용 조건 때문에 포함하지 않는다. 그래서 이 저장소만으로는 다시 학습할 수 없고, 그림 생성만 할 수 있다.
