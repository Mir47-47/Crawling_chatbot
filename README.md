# 충남대학교 Campus ChatBot Term Project

이 프로젝트는 `src/classifier.ipynb`를 기준으로 Task 1, Task 2, Task 3을 순서대로 실행합니다.

> 보안 및 저장소 용량 관리를 위해 API 키(`API_KEY.md`, `.env`), 원본/가공
> 데이터(`data/`), 학습 모델(`model/`, `models/`), 크롤링 캐시(`cache/`)와
> 실행 결과(`outputs/`)는 Git에서 제외됩니다. 실행 전 필요한 파일을 로컬에
> 준비하고 `.env.example`을 복사해 환경 변수를 설정하세요.

## 저장소 구성

```text
src/          공통 분류·검색·RAG·LLM 로직
src/tools/    공지, 학사일정, 식단, 버스 등 공식 페이지 도구
scripts/      데이터 및 로컬 산출물 생성 스크립트
tests/        네트워크와 대형 모델 없이 실행되는 단위 테스트
config/       허용 도메인과 공식 소스 설정
notebooks/    Colab 실행 wrapper
```

`data/`, `model/`, `models/`, `cache/`, `outputs/`는 실행 중 생성되거나
별도로 제공받는 로컬 산출물이며 Git에 포함하지 않습니다. 기본 실행에 필요한
파일 이름은 `.env.example`과 아래 실행 명령에 명시되어 있습니다.

## 1. classifier.ipynb 사용 방법

1. 프로젝트 폴더를 Colab Drive 또는 로컬 환경에 그대로 둡니다.
2. `src/classifier.ipynb`를 엽니다.
3. `0. Colab/Drive 프로젝트 경로 설정` 셀을 실행합니다.
4. `0-1. requirements 설치` 셀을 실행합니다.
5. 필요한 Task 셀을 순서대로 실행합니다.

## 2. Task 1. Question Classification

목표:

```text
data/test_cls.json -> outputs/cls_output.json
```

Task 1은 업로드된 분류기 모델 `model/classifier.joblib`을 사용해 질문을 5개 라벨 중 하나로 분류합니다.

출력 형식:

```json
[
  {
    "question": "질문 내용",
    "label": 0
  }
]
```

노트북에서 실행되는 명령:

```bash
python3 src/classifier.py \
  --model model/classifier.joblib \
  --test data/test_cls.json \
  --output outputs/cls_output.json \
  --submit-format \
  --no-gold
```

## 3. Task 2. ChatBot JSON Output

목표:

```text
data/test_chat.json -> outputs/chat_output.json
data/test_realtime.json -> outputs/realtime_output.json
```

Task 2는 각 질문을 먼저 classifier로 라벨 분류한 뒤, 분류된 라벨에 맞는 답변을 생성해 JSON으로 저장합니다. `cls_output.json`은 만들지 않고, Task 1에서 따로 생성합니다.

출력 형식:

```json
[
  {
    "user": "질문 내용",
    "model": "챗봇 응답"
  }
]
```

노트북에서 실행되는 명령:

```bash
bash ./chatbot.sh --no-ui
```

## 4. Task 3. Web Chat UI

목표: 직접 질문을 입력할 수 있는 Gradio UI 실행

Task 3은 `chatbot.sh`를 인자 없이 실행합니다. 기본 동작은 chat/realtime JSON 결과를 먼저 생성한 뒤 UI를 실행하는 방식입니다. tool/crawler와 기본 timeout은 스크립트 안에 설정되어 있어 Colab에서도 별도 환경변수 없이 실행합니다.

노트북에서 실행되는 명령:

```bash
bash ./chatbot.sh
```

UI 서버가 실행되는 동안 Task 3 셀은 계속 실행 상태로 남습니다. 종료하려면 Colab 셀 실행을 중지하면 됩니다.

## 5. 라벨 기준

| label | 유형 |
|---:|---|
| 0 | 졸업요건 |
| 1 | 학교 공지사항 |
| 2 | 학사일정 |
| 3 | 식단 안내 |
| 4 | 통학/셔틀버스 |

## 6. 터미널 실행

노트북 대신 터미널에서 실행할 때는 아래 명령을 사용합니다.

먼저 프로젝트 폴더로 이동한 뒤 requirements를 설치합니다.

```bash
cd /content/drive/MyDrive/cnu-life-qa  # Colab 예시 경로
python3 -m pip install -r requirements.txt
```

로컬 환경에서는 자신의 프로젝트 경로로 이동한 뒤 같은 설치 명령을 실행하면 됩니다.

```bash
cd /path/to/cnu-life-qa
python3 -m pip install -r requirements.txt
```

환경 설정은 예시 파일에서 시작합니다. `.env`는 Python 진입점과
`chatbot.sh`가 자동으로 읽으며 Git에 커밋되지 않습니다.

```bash
cp .env.example .env
```

공공데이터 API를 사용할 때는 키를 코드나 문서에 적지 말고 `.env`의
`CNU_BUS_API_KEY`, `CNU_BUS_STATION_API_KEY`, `CNU_BUS_LOCATION_API_KEY`에
입력하세요.

설치가 끝나면 아래 명령으로 실행합니다. GGUF 모델 실행에 필요한 `llama-cpp-python`은 CUDA 환경에 맞춰 실행 중 자동 설치를 시도합니다.

Colab Drive 경로에서 `./chatbot.sh: bad interpreter: Permission denied`가 뜨면 Drive 마운트에서 스크립트 직접 실행이 막힌 경우입니다. 이때는 `bash ./chatbot.sh`처럼 실행하면 됩니다.

```bash
bash ./chatbot.sh         # chat/realtime JSON 생성 후 UI 실행
bash ./chatbot.sh --no-ui # chat/realtime JSON만 생성
bash ./chatbot.sh --ui    # UI만 실행
```

실행 권한이 허용되는 로컬 경로나 `/content` 경로에서는 기존처럼 `./chatbot.sh`로 실행해도 됩니다.

## 개발 및 검증

기능 변경 전후에는 대형 모델이나 외부 네트워크가 필요 없는 기본 검증을 실행합니다.

```bash
python3 -m pip install 'pytest>=8,<10'
python3 -m compileall -q src scripts tests
python3 -m pytest
```

같은 검증은 GitHub Actions에서도 push와 pull request마다 자동 실행됩니다.
공통 답변 진입점은 `src.rag.answer()`이며, wrapper는 분류·검색·LLM 로직을
복사하지 않고 이 함수를 호출합니다.
