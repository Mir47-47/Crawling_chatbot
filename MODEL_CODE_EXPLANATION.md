# 충남대학교 Campus ChatBot 코드 설명

## 최신 구현 상태

- Task 1 분류 결과는 `src/classifier.ipynb`에서 `data/test_cls.json -> outputs/cls_output.json` 경로로 따로 생성한다.
- `chatbot.sh` 기본 실행은 `outputs/chat_output.json`, `outputs/realtime_output.json`만 생성하고, `cls_output.json`은 생성하지 않는다.
- 기본 답변 백엔드는 llama.cpp의 `unsloth/Qwen3.5-9B-GGUF` 모델이다. `--auto`와 `--qwen`도 같은 백엔드를 선택한다.
- tool 결과, fallback 근거, template guard 내용은 최종 답변이 아니라 LLM prompt context로 전달된다.
- `chatbot.sh`는 기본적으로 tool/crawler를 켠다. 별도 설정이 없으면 요청당 timeout은 10초이고, 예시 환경 파일은 5초를 지정한다. Colab Drive 경로에서 직접 실행 권한 문제가 나면 `bash ./chatbot.sh`로 실행한다. [환경 설정 예시](.env.example) · [실행 스크립트](chatbot.sh)
- 학과 공지 최신글은 실제 공지 게시판 URL을 우선하고, 최근 1개월 내 글이 없으면 확인 가능한 최신 게시글을 LLM context로 전달한다.
- 대중교통/시내버스 질문은 경로 안내와 함께 버스 도착정보 API 결과 또는 도착정보 확인 실패 사실을 LLM context로 전달한다.
- 학생회관 식당은 주말/공휴일이면 운영하지 않는 것으로 먼저 안내한다.

## 1. 프로젝트 목적

이 프로젝트는 충남대학교 재학생 질문을 5개 유형으로 분류하고, 유형에 맞는 답변을 생성하는 Campus ChatBot이다.
과제 제출 기준에 맞춰 `classifier.ipynb`는 분류 결과를 만들고, `chatbot.sh`는 챗봇 응답 JSON과 UI를 실행한다.

## 2. 지원하는 질문 라벨

| label | 이름 | 주요 질문 |
|---:|---|---|
| 0 | 졸업요건 | 졸업학점, 졸업자가진단, 전공/교양 이수, 학과별 졸업요건 |
| 1 | 학교 공지사항 | 학교/학과 공지, 장학금, 최신 공지, 학과 게시판 |
| 2 | 학사일정 | 수강신청, 정정기간, 시험, 개강/종강, 휴학/복학 일정 |
| 3 | 식단 안내 | 학생식당, 학식, 생활관/기숙사 식단 |
| 4 | 통학/셔틀버스 | 교내 셔틀버스, 정류장, 시간표, 일반 시내버스/대중교통 경로, 버스 도착정보 |

라벨 정의와 키워드 fallback은 `src/campus_labels.py`에 있다.

## 3. 전체 실행 흐름

다이어그램은 기본 답변 경로를 보여 준다. 공식 URL을 요청했지만 제공할 주소가 없으면 응답 함수가 안내 메시지를 바로 반환한다. [예외 처리](src/campus_chatbot.py#L1367-L1382)

```mermaid
flowchart TD
    Q["사용자 질문"] --> C["질문 유형 분류"]
    C --> R["유형별 조회와 정책 적용"]
    R --> T["공식 페이지 및 공공 교통 API"]
    R --> S["로컬 corpus 및 crawl snapshot"]
    R --> P["답변 정책과 근거 안내"]
    T --> P
    S --> P
    P --> G["llama.cpp · Qwen3.5-9B Q6_K"]
    G --> O["JSON 출력 또는 Gradio UI"]
```

기본 조회 순서는 실시간 도구, 로컬 corpus, crawl snapshot이다. 설정으로 로컬 근거를 우선할 수 있으며, 일부 식단·학사일정·교통 결과는 질문의 조건을 보존하기 위해 별도로 처리한다. [도구 디스패처](src/tool_router.py) · [로컬 corpus](src/fallback_corpus.py) · [Crawl snapshot](src/crawl_snapshot.py)

Task 1은 분류기 CLI에서 끝난다. 배치 JSON과 Gradio는 각각 분류 결과를 `generate_answer()`에 전달한다. 이전 호출 형식을 지원하는 `agent.answer_question()`은 `rag.answer()`를 통해 같은 응답 함수를 사용한다. [배치 및 응답](src/campus_chatbot.py) · [UI](src/chatbot_ui.py) · [Agent](src/agent.py) · [RAG 어댑터](src/rag.py)

기본 제출 실행은 다음 두 가지다.

```bash
# JSON 생성만
./chatbot.sh --no-ui

# JSON 생성 후 UI 실행
./chatbot.sh
```

## 4. 분류기 구조

### 파일

- `src/classifier.py`
- `src/classifier.ipynb`
- `data/train.json`
- `data/valid.json`
- `data/test_cls.json`
- `model/classifier.joblib`
- `model/label_mapping.json`

### 동작

1. `data/train.json`을 읽어 질문과 label을 학습한다.
2. scikit-learn 파이프라인은 단어 경계를 포함하는 문자 2~5-gram TF-IDF와 클래스 가중치를 균형화한 로지스틱 회귀를 사용한다.
3. 저장 모델은 `model/classifier.joblib`에 저장된다.
4. 설정과 인덱스가 준비되면 Sentence Transformers 임베딩의 코사인 유사도를 바탕으로 가까운 질문들의 라벨을 가중 투표한다. 기본 예측과 의미 투표의 신뢰도 조건에 따라 라벨을 보정한 뒤 도메인별 규칙을 적용한다. [분류 파이프라인](src/classifier.py) · [의미 보정](src/semantic_classifier.py)
5. `data/test_cls.json`을 예측해서 `outputs/cls_output.json`을 만든다.

공식 제출 형식은 다음과 같다.

```json
[
  {
    "question": "질문 내용",
    "label": 2
  }
]
```

### fallback

`joblib` 또는 `scikit-learn`이 없거나 모델 로딩이 실패하면 `src/campus_labels.py`의 키워드 기반 fallback 분류기가 동작한다.
다만 제출 성능을 위해서는 `requirements.txt` 설치 후 TF-IDF 모델을 사용하는 것이 기본이다.

## 5. 챗봇 응답 생성 구조

### 파일

- `src/campus_chatbot.py`
- `src/qwen_llm.py`
- `src/chatbot_ui.py`
- `src/realtime_model.py`
- `chatbot.sh`

### 동작

1. `data/test_chat.json`과 `data/test_realtime.json`을 읽는다.
2. 각 `user` 질문을 분류한다.
3. 분류 label에 맞는 답변 정책과 tool 결과를 준비한다.
4. backend 설정에 따라 Qwen3/GGUF LLM 응답을 만든다.
5. `outputs/chat_output.json`, `outputs/realtime_output.json`에 저장한다.

공식 제출 형식은 다음과 같다.

```json
[
  {
    "user": "질문 내용",
    "model": "챗봇 응답"
  }
]
```

`chatbot.sh`는 `outputs/cls_output.json`을 생성하지 않는다. 분류 제출 파일은 Task 1에서 생성한다.

## 6. Qwen3.5 9B Q6_K GGUF llama.cpp 답변 backend

### 파일

- [GGUF 로딩 및 추론](src/llama_cpp_llm.py)
- [공통 프롬프트 구성](src/qwen_llm.py)

### 역할

기본 답변 backend는 `src/llama_cpp_llm.py`이다. Hugging Face `unsloth/Qwen3.5-9B-GGUF`에서
`Qwen3.5-9B-Q6_K.gguf`를 자동 다운로드한 뒤 `llama.cpp` CUDA offload로 로딩한다.
`src/qwen_llm.py`의 공통 prompt builder를 그대로 사용한다.
실행 중 모델 오류는 기본적으로 호출자에게 전달된다. `CNU_LLM_FALLBACK_ON_FAILURE=1`을 설정하면 템플릿 답변을 허용한다. [응답 처리](src/campus_chatbot.py)

프롬프트에는 다음 정보가 들어간다.

- 사용자 질문
- 예측 label
- label 설명
- 공식 출처 URL
- tool_result가 있으면 크롤링/파싱된 실제 정보

Qwen/GGUF 답변 규칙은 다음과 같다.

- 제공된 tool/source 정보만 근거로 답한다.
- 날짜, 메뉴, 운행 여부를 지어내지 않는다.
- `<think>` 사고 과정은 제거한다.
- 한국어로 짧고 자연스럽게 답한다.

실행 환경에서 `llama-cpp-python`이 없으면 Python/CUDA 정보를 확인한다. Python 3.10~3.12에서는 CUDA prebuilt wheel을 먼저 시도하고, 불가능하면 CUDA Toolkit/nvcc source build를 시도한다. 자동 설치는 기본적으로 `--no-deps`로 실행해 numpy 같은 기존 패키지를 강제로 올리지 않는다. GGUF 파일이 없으면 Hugging Face에서 자동 다운로드한다.

실행 예시는 다음과 같다.

```bash
# 기본값: HF unsloth/Qwen3.5-9B-GGUF:Q6_K 자동 다운로드 + llama.cpp CUDA offload
./chatbot.sh --no-ui

# GGUF 다운로드 대상 명시
export CNU_GGUF_REPO_ID=unsloth/Qwen3.5-9B-GGUF
export CNU_GGUF_FILENAME=Qwen3.5-9B-Q6_K.gguf
./chatbot.sh --llama-cpp --no-ui

# 직접 받은 로컬 GGUF 파일 사용
export CNU_GGUF_MODEL_PATH=models/Qwen3.5-9B-Q6_K.gguf
./chatbot.sh --llama-cpp --no-ui

# 모델을 실제로 올리지 않고 prompt 연결만 확인
CNU_LLM_DRY_RUN=1 ./chatbot.sh --llama-cpp --no-ui
```

## 7. Tool dispatcher 구조

### 파일

- `src/tool_router.py`
- `src/tool_types.py`
- `src/web_fetcher.py`
- `src/url_utils.py`
- `config/source_seeds.json`
- `src/tools/*.py`

### label별 tool

| label | tool 파일 | 역할 |
|---:|---|---|
| 0 | `graduation_tool.py` | 졸업요건, 학과 졸업 기준, 졸업자가진단 안내 |
| 1 | `notice_tool.py` | 학교/학과 공지사항, 장학금 공지, 게시판 상세 글 |
| 2 | `calendar_tool.py` | 학사일정, 수강신청/정정/시험/개강/종강 일정 |
| 3 | `menu_tool.py` | 학생식당/생활관 식단 |
| 4 | `bus_tool.py` | 셔틀버스 시간표/정류장, 일반 대중교통 경로, 학교행 버스 도착정보 |

도구 실행은 환경변수로 제어한다. 기본 흐름은 도구 결과를 LLM context로 전달하고, Qwen3 GGUF가 최종 답변을 생성한다. 도구 결과가 최종 답변을 대체하지 않는다.

```bash
./chatbot.sh
./chatbot.sh --no-ui
# 모델을 실제로 올리지 않고 prompt 연결만 확인할 때
CNU_LLM_DRY_RUN=1 ./chatbot.sh --llama-cpp --no-ui
```

현재 `chatbot.sh`의 JSON 생성과 UI는 기본적으로 tool을 켜고 실행한다. tool 결과는 LLM prompt context로 전달된다. 네트워크가 막히거나 학교 페이지 응답이 느리면 cache/stale cache를 사용하고, 그래도 실패하면 label별 공식 안내 fallback을 LLM context로 전달한다. `CNU_CHAT_META=1`을 켜면 `tool_name`, `tool_success`, `tool_error`가 JSON에 포함되어 Colab 실패 원인을 확인할 수 있다.

## 8. 식단 tool 설명

### 파일

- `src/tools/menu_tool.py`
- `src/tools/menu_parsers.py`

식단은 두 페이지 구조가 달라서 parser를 분리했다.

| source | URL | 처리 내용 |
|---|---|---|
| 학생식당 | `https://mobileadmin.cnu.ac.kr/food/index.jsp` | 학생회관별 조식/중식/석식 메뉴 |
| 생활관 | `https://dorm.cnu.ac.kr/html/kr/sub04/sub04_040301.html` | 기숙사/생활관 식단 |

질문에서 날짜, 요일, 식사 종류, 식당 유형을 추출해 관련 메뉴를 우선 반환한다.

## 9. 셔틀/버스 tool 설명

### 파일

- `src/tools/bus_tool.py`

셔틀버스와 일반 대중교통 질문을 구분한다.

- “셔틀버스 시간표”, “셔틀 정류장” → 교내 셔틀버스 페이지
- “통학할 때 일반버스”, “대중교통”, “유성온천역” → 시내버스/대중교통 경로와 버스 도착정보

셔틀버스 페이지는 HTML table을 파싱해서 시간표와 정류장을 직접 요약한다.
시내버스/대중교통 질문은 `data/cnu_bus_reference.json`의 공식 경로 참고 데이터와 공공데이터포털 버스 도착정보 API를 함께 사용한다. 도착 예정 시각이 있으면 탑승 정류소 기준으로 포함하고, API 설정/출발지 정류소 조회가 실패하면 도착정보를 현재 확인하지 못했다고 명시하는 근거를 LLM context에 넣는다.
단순히 URL만 안내하지 않도록 구현했다.

## 10. 공지사항/학과 tool 설명

### 파일

- `src/tools/notice_tool.py`
- `src/board_discovery.py`
- `src/department_discovery.py`

학과명이 들어간 질문은 학과 홈페이지 seed를 찾고, 공지사항/학사공지/장학공지 게시판 후보를 발견한다.
목록 페이지에서 관련 게시글을 찾은 뒤 상세 페이지 본문과 첨부파일을 가능한 범위에서 읽는다.
학과 최신 공지는 `notice.do`, `community/notice.do`, 학부공지/학사공지/학사정보처럼 실제 공지 게시판으로 보이는 URL을 우선한다. 홈페이지 메뉴의 교육과정/졸업시험범위 같은 일반 학부 페이지가 최신 공지 후보를 밀어내지 않도록 보정했다. 최근 1개월 내 공지가 없더라도 게시판 링크만 반환하지 않고 확인 가능한 최신 게시글 제목·등록일·출처를 fallback 근거로 넣는다.
네트워크나 파싱이 실패해도 가능한 경우 fallback 근거를 LLM context로 넣어 답변 생성을 이어간다.

## 11. 웹 UI

### 파일

- `src/chatbot_ui.py`

Gradio 기반 UI다.
`./chatbot.sh` 실행 후 chat/realtime JSON 생성이 끝나면 자동으로 UI를 실행한다.
Colab에서는 share URL이 열릴 수 있게 설정되어 있다.

## 12. 주요 실행 명령

프로젝트 루트에서 [Quick start](README.md#quick-start)의 환경 설정을 먼저 적용한다. 학습 전 입력 파일 준비와 정규화 동작은 [평가 재현 절차](docs/EXPERIMENTS.md#question-classification)를 참고한다.

```bash
# 의존성 설치
pip install -r requirements.txt

# 분류기 학습/검증
./train_classifier.sh

# classifier 제출 JSON 생성
python3 src/classifier.py --test data/test_cls.json --output outputs/cls_output.json --submit-format

# 챗봇 JSON 생성만
./chatbot.sh --no-ui

# 챗봇 JSON 생성 + UI 실행
./chatbot.sh

# tool/debug meta 확인. 제출 형식이 아니므로 확인 후 일반 실행으로 되돌린다.
CNU_CHAT_META=1 CNU_LLM_DRY_RUN=1 ./chatbot.sh --llama-cpp --no-ui
```

## 13. 제출 시 생성되는 출력 파일

| 파일 | 생성 명령 | 내용 |
|---|---|---|
| `outputs/cls_output.json` | `src/classifier.ipynb` 또는 `classifier.py` | 분류 예측 결과 |
| `outputs/chat_output.json` | `chatbot.sh` | 챗봇 응답 결과 |
| `outputs/realtime_output.json` | `chatbot.sh` | 실시간 테스트 응답 결과 |

이 파일들은 실행 산출물이므로 저장소 정리 시 삭제해도 된다.
평가자는 실행 명령으로 다시 생성할 수 있다.

## 14. 발표에서 강조할 점

1. 질문 분류는 TF-IDF + LogisticRegression으로 빠르고 안정적으로 수행한다.
2. 답변은 label별 정책과 tool_result를 함께 사용한다.
3. Qwen3.5 9B Q6_K GGUF는 llama.cpp CUDA offload로 최종 자연어 응답 생성에 사용하고, 구체 정보는 공식 충남대 페이지에서 가져온다.
4. 네트워크 실패는 저장 근거 fallback으로 보강하지만, 기본 답변 생성은 LLM을 통과한다. 모델 로딩 실패 시에는 비-LLM 답변을 자동 반환하지 않는다.
5. `cls_output.json`은 Task 1에서, `chat_output.json`/`realtime_output.json`은 `chatbot.sh`에서 분리 생성한다.
6. `chatbot.sh` 하나로 chat/realtime JSON 생성과 UI 실행이 가능하다.

## 15. 남은 주의점

- Qwen3.5 9B GGUF Q6_K은 `llama-cpp-python` CUDA 빌드를 사용한다. `llama-cpp-python`이 없으면 자동 설치를 시도하고, GGUF 모델 파일은 Hugging Face에서 자동 다운로드된다.
- Colab에서는 반드시 `requirements.txt` 설치 후 실행해야 한다.
- tool 기반 실시간 크롤링은 네트워크 상태와 학교 홈페이지 구조 변경에 영향을 받을 수 있다.
- 평가 JSON 생성은 기본적으로 tool을 켠다. 제출 형식을 유지하려면 `CNU_CHAT_META`는 끄고 실행한다. 디버깅 시에만 `CNU_CHAT_META=1`을 사용한다.
