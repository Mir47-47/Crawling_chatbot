# CNU Campus ChatBot 발표 자료

최종 갱신: 2026-06-09

발표 범위는 두 가지로 좁힌다.

1. 라벨 분류기를 어떻게 만들었는가
2. 답변 챗봇을 어떻게 만들었는가

UI 디자인, 세부 API 설정, 모든 tool 내부 구현은 발표의 중심이 아니다. 필요한 경우 답변 챗봇 구조를 설명하는 보조 근거로만 짧게 언급한다.

현재 기본/제출 경로의 최종 답변은 GGUF LLM을 통해 생성된다. template guard는 최종 답변을 직접 반환하지 않고, LLM에게 제공되는 안전 지침/근거 context로 사용한다.

---

## 1. 프로젝트 요약

이 프로젝트는 충남대학교 재학생 질문을 5개 유형으로 분류하고, 유형에 맞는 공식 근거를 찾아 답변하는 Campus ChatBot이다.

지원 라벨은 다음 5개이다.

| label | 유형 | 예시 질문 |
|---:|---|---|
| 0 | 졸업요건 | 졸업자가진단은 어디서 확인해? |
| 1 | 학교 공지사항 | 최근 장학금 공지 알려줘 |
| 2 | 학사일정 | 이번 학기 종강일 언제야? |
| 3 | 식단 안내 | 오늘 학생식당 메뉴 뭐야? |
| 4 | 통학/셔틀버스 | 구암역에서 충남대 어떤 버스 타야 해? |

전체 구조는 다음과 같다.

```text
사용자 질문
  -> 라벨 분류기
  -> label별 tool 실행
  -> 공식 페이지/API 또는 fallback 근거 수집
  -> GGUF LLM 답변 생성
  -> outputs/chat_output.json, outputs/realtime_output.json 또는 Gradio UI 출력
```

발표에서 강조할 핵심은 “LLM이 기억으로 바로 답하는 구조가 아니라, 먼저 질문 유형을 분류하고 해당 유형의 근거를 조회한 뒤 답변한다”는 점이다.

---

## 2. 라벨 분류기 구현

### 2.1 사용 파일

| 파일 | 역할 |
|---|---|
| `src/classifier.py` | 분류기 학습/예측 실행 |
| `src/campus_labels.py` | 라벨 이름, 설명, 키워드 fallback |
| `src/semantic_classifier.py` | 문장 임베딩 기반 의미 보정 |
| `data/train.json` | 학습 데이터 |
| `data/valid.json` | 검증 데이터 |
| `data/test_cls.json` | 제출용 분류 입력 |
| `model/classifier.joblib` | 학습된 분류 모델 |
| `model/semantic_classifier.joblib` | 의미 기반 보정 모델 |

### 2.2 데이터 구성

현재 데이터는 5개 라벨이 비교적 균형 있게 들어가도록 구성했다.

| 파일 | 전체 row | label 0 | label 1 | label 2 | label 3 | label 4 |
|---|---:|---:|---:|---:|---:|---:|
| `data/train.json` | 10053 | 2000 | 2000 | 2000 | 2000 | 2053 |
| `data/valid.json` | 471 | 89 | 73 | 92 | 96 | 121 |
| `data/test.json` | 1021 | 200 | 200 | 200 | 200 | 221 |

분류 제출 입력은 다음 파일을 사용한다.

```text
data/test_cls.json: 47건
outputs/cls_output.json: 분류 결과
```

### 2.3 모델 구조

분류기는 세 단계로 구성했다.

```text
1차: TF-IDF + LogisticRegression
2차: sentence-transformers semantic kNN 보정
3차: high-signal keyword guard rule
```

1차 모델:

- 문자 단위 `char_wb` TF-IDF n-gram을 사용한다.
- 한국어 질문은 띄어쓰기와 표현 변형이 많기 때문에 단어 단위보다 문자 n-gram이 안정적이다.
- 분류기는 `LogisticRegression(class_weight=balanced)`를 사용한다.
- 빠르게 학습되고, 제출 환경에서 실행 부담이 작다.

2차 semantic 보정:

- `sentence-transformers`로 학습 질문과 입력 질문을 임베딩한다.
- 입력 질문이 기존 학습 질문과 의미적으로 가까우면 kNN 방식으로 라벨을 보정한다.
- 예를 들어 `충남대로 어떻게 와?`, `학교 가려면 뭐 타야 해?`처럼 키워드가 조금 달라도 교통 질문으로 보정할 수 있다.

3차 guard rule:

- 일부 질문은 오분류되면 답변 품질이 크게 깨진다.
- 그래서 졸업, 식단, 학사일정, 버스처럼 신호가 강한 표현은 마지막에 보정한다.
- 예: `유성온천역`, `대전역`, `충남대로`, `몇 번 버스`, `언제 와`가 있으면 교통 라벨 가능성을 강하게 본다.

### 2.4 분류 실행 흐름

```text
질문 입력
  -> 저장된 classifier.joblib 로드
  -> TF-IDF + LogisticRegression 예측
  -> semantic classifier가 필요한 경우 보정
  -> high-signal rule로 최종 보정
  -> label 0~4 반환
```

실행 명령:

```bash
python3 src/classifier.py --test data/test_cls.json --output outputs/cls_output.json --submit-format
```

분류 결과 형식:

```json
[
  {
    "question": "이번 학기 종강일 언제야?",
    "label": 2
  }
]
```

### 2.5 분류기 발표 포인트

- 단순 키워드 분류만 사용하지 않았다.
- 기본은 지도학습 모델이고, 의미 기반 보정과 규칙 기반 보정을 함께 썼다.
- 한국어 질문의 표현 다양성을 고려해 문자 n-gram과 임베딩 보정을 조합했다.
- 교통 질문처럼 다양한 표현이 나오는 라벨은 train/valid/test 데이터에 질문 변형을 많이 추가했다.

---

## 3. 답변 챗봇 구현

### 3.1 사용 파일

| 파일 | 역할 |
|---|---|
| `src/campus_chatbot.py` | 답변 생성 전체 orchestration |
| `src/tool_router.py` | 라벨별 tool 실행 |
| `src/tool_types.py` | ToolResult 공통 반환 형식 |
| `src/tools/graduation_tool.py` | 졸업요건 조회 |
| `src/tools/notice_tool.py` | 공지사항 조회 |
| `src/tools/calendar_tool.py` | 학사일정 조회 |
| `src/tools/menu_tool.py` | 식단 조회 |
| `src/tools/bus_tool.py` | 셔틀/시내버스 조회 |
| `src/llama_cpp_llm.py` | Qwen3 GGUF llama.cpp backend |
| `src/qwen_llm.py` | prompt 구성과 답변 후처리 |
| `data/fallback_corpus.json` | 저장된 공식 근거 fallback |
| `data/cnu_bus_reference.json` | 충남대행 버스 참고 데이터 |

### 3.2 챗봇 전체 흐름

답변 챗봇은 `src/campus_chatbot.py`의 `generate_answer()`가 중심이다.

```text
사용자 질문
  -> classify()로 label 예측
  -> run_tool_for_question()으로 label별 tool 실행
  -> ToolResult 수집
  -> 실시간 결과가 없으면 fallback corpus/snapshot 확인
  -> GGUF LLM prompt에 tool context 삽입
  -> 답변 후처리
  -> JSON 형식으로 저장
```

핵심은 질문을 바로 LLM에 넣지 않고, 먼저 라벨에 맞는 공식 근거를 찾는다는 점이다.

### 3.3 Tool call 구조

이 프로젝트의 tool call은 OpenAI function calling이 아니라 local Python dispatcher 방식이다.

```text
label 0 -> graduation_tool
label 1 -> notice_tool
label 2 -> calendar_tool
label 3 -> menu_tool
label 4 -> bus_tool
```

`tool_router.py`는 분류된 label을 보고 해당 tool 함수를 호출한다.

공통 반환 형식은 `ToolResult`이다.

```text
tool_name
label
query
success
items[]
error
used_cache
debug_info
```

각 item은 다음 정보를 가진다.

```text
title
url
source_title
date
snippet
content
confidence
match_type
metadata
```

이렇게 공통 포맷을 사용하면 각 tool이 다른 페이지/API를 조회하더라도 LLM prompt와 UI에서는 같은 방식으로 처리할 수 있다.

### 3.4 실시간 조회와 fallback

기본 정책은 live-first이다.

```text
1. 공식 페이지/API 실시간 조회
2. 결과가 있으면 ToolResult 사용
3. 결과가 없거나 실패하면 data/fallback_corpus.json 검색
4. 필요하면 crawl snapshot fallback 검색
5. 그래도 근거가 부족하면 공식 확인 필요 안내
```

이 구조를 둔 이유:

- 식단, 공지, 버스 도착정보처럼 자주 바뀌는 정보는 실시간 조회가 필요하다.
- 하지만 발표/평가 환경에서 네트워크나 API가 실패할 수 있다.
- 그래서 저장된 공식 근거 fallback을 두어 JSON 생성과 UI가 중단되지 않게 했다.

### 3.5 라벨별 답변 근거

| label | 챗봇이 찾는 근거 |
|---:|---|
| 0 | 학과 졸업요건 게시글, 첨부파일, 통합정보시스템 졸업자가진단 안내 |
| 1 | 대표 홈페이지/Plus/학과 공지 게시판의 최근 글 |
| 2 | 공식 학사일정 페이지의 날짜와 이벤트 |
| 3 | 학생식당/생활관 식단표 |
| 4 | 셔틀버스 공식 페이지, 충남대 교통편 안내, 공공데이터포털 버스 도착정보 API |

답변 생성 정책:

- tool 결과에 없는 날짜, 메뉴, 버스 도착 시각, 졸업요건을 만들어내지 않는다.
- confidence가 낮거나 직접 일치하지 않으면 단정하지 않는다.
- 학과별 졸업요건은 학과/입학연도/전과/편입 여부에 따라 달라질 수 있음을 안내한다.
- 셔틀버스와 일반 시내버스는 답변에서 구분한다.
- 대중교통/시내버스 질문은 경로 안내와 함께 버스 도착 예정 시각 또는 도착정보 확인 실패 사실을 포함한다.

### 3.6 LLM backend

기본 답변 backend는 Qwen3 GGUF + llama.cpp이다.

```text
repo: unsloth/Qwen3.5-9B-GGUF
file: Qwen3.5-9B-Q6_K.gguf
backend: llama_cpp
```

LLM에 넣는 prompt context:

```text
사용자 질문
예측 label과 label 설명
라벨별 답변 정책
ToolResult 요약
공식 출처 후보
```

LLM 후처리:

- `<think>` 같은 사고 과정 제거
- 너무 긴 답변 압축
- 끊긴 문장 보정
- 내부 tool/debug 이름이 본문에 직접 노출되지 않도록 정리
- 졸업요건/학사일정/버스처럼 위험한 영역은 template guard 내용을 LLM 입력 지침으로 넣어 안전하게 답변 생성

### 3.7 JSON 생성

챗봇 제출/검증 입력은 `data/test_chat.json`과 `data/test_realtime.json`이다. `chatbot.sh`는 chat/realtime 답변만 생성하며, `outputs/cls_output.json`은 Task 1에서 `src/classifier.ipynb`로 따로 생성한다.

```text
data/test_chat.json: 8건
outputs/chat_output.json: 챗봇 답변 결과
data/test_realtime.json: 61건
outputs/realtime_output.json: 실시간 질문 답변 결과
```

실행 명령:

```bash
./chatbot.sh --no-ui
```

GGUF 모델을 실제로 올리지 않고 연결만 확인할 때:

```bash
CNU_LLM_DRY_RUN=1 ./chatbot.sh --llama-cpp --no-ui
```

모델을 실제로 올리지 않고 prompt 연결만 빠르게 확인할 때는 `CNU_LLM_DRY_RUN=1`을 사용한다. 기본/제출 경로는 Qwen3.5 9B Q6_K GGUF LLM을 사용한다.

```bash
CNU_LLM_DRY_RUN=1 ./chatbot.sh --llama-cpp --no-ui
```

출력 형식:

```json
[
  {
    "user": "오늘 학생식당 메뉴 뭐야?",
    "model": "[식단 안내] 확인된 관련 정보입니다. ..."
  }
]
```

기본 제출 형식에는 tool metadata를 넣지 않는다. 디버깅할 때만 아래처럼 meta를 켠다.

```bash
CNU_CHAT_META=1 ./chatbot.sh --no-ui
```

### 3.8 챗봇 발표 포인트

- 답변 챗봇은 LLM 단독 답변이 아니다.
- 먼저 분류기가 질문 유형을 정하고, 그 유형에 맞는 공식 근거 tool을 실행한다.
- LLM은 tool 결과를 읽고 자연어 답변으로 정리하는 역할이다.
- 실시간 조회 실패에 대비해 fallback corpus를 두고, 이 fallback 근거도 LLM context로 전달한다.
- 위험한 질문은 template guard를 최종 답변으로 바로 반환하지 않고, LLM 입력 지침으로 넣어 근거 없는 내용을 만들지 않도록 했다.

---

## 4. 최근 검증 결과

당시 검증 기록에서 참조하는 로컬 산출물:

```text
outputs/answer_quality_check.json
```

당시 실행 조건:

```text
CNU_CHAT_BACKEND=llama_cpp
CNU_LLM_DRY_RUN=1
대표 질문 39개
```

이 검증은 모델 가중치를 로드하지 않는 dry-run이었다. 로컬 출력과 실제 모델 평가 범위는 [Evaluation and reproducibility](docs/EXPERIMENTS.md#answer-generation-and-verification)를 참고한다.

검증한 질문군:

- 졸업요건/졸업자가진단/학과별 졸업요건
- 학교/학과별 공지
- 학사일정
- 어제/오늘/내일/모레 학식
- 셔틀버스 시간표/운영 여부
- 외부 출발지에서 충남대까지 오는 시내버스

최근 보정한 품질 문제:

- 외부 출발지 시내버스 질문이 `[통학/셔틀버스]`로 표시되던 것을 `[시내버스]`로 구분
- 외부 출발지/대중교통 질문에서 버스 도착 예정 시각 또는 도착정보 확인 실패 사실을 함께 안내
- 사회학과/수학과/농업경제학과 등 학과 최신 공지는 실제 공지 게시판을 우선하고, 최근 1개월 글이 없으면 확인 가능한 최신 게시글 fallback 제공
- `오늘은(는)` 같은 날짜 문구를 `오늘 기준 날짜는 ...`으로 보정
- 졸업요건 질문에서 근거 제목만 나열하지 않고 공통 졸업요건/자가진단 안내 제공
- 긴 학사일정/셔틀 시간표 답변이 중간에 잘리지 않도록 LLM 입력용 summary guard 추가

---

## 5. 발표 슬라이드 구성안

### Slide 1. 프로젝트 개요

- 충남대학교 생활 정보 챗봇
- 질문을 5개 라벨로 분류
- 라벨별 공식 근거를 조회해 답변 생성

### Slide 2. 전체 처리 흐름

```text
질문 -> 라벨 분류 -> tool 실행 -> 공식 근거 수집 -> LLM 답변 -> JSON/UI 출력
```

강조:

- LLM에 바로 묻는 구조가 아니다.
- 분류기와 tool call이 먼저 실행된다.

### Slide 3. 라벨 분류기

- `TF-IDF + LogisticRegression`
- `sentence-transformers` semantic kNN 보정
- high-signal guard rule
- 5개 라벨 균형 데이터 구성

### Slide 4. 분류 데이터와 결과

- `train.json`: 10053건
- `valid.json`: 471건
- `test.json`: 1021건
- `test_cls.json`: 47건
- 공개 저장소에서 확인 가능한 평가 범위와 재현 조건은 [Evaluation and reproducibility](docs/EXPERIMENTS.md)를 참고한다.

### Slide 5. 답변 챗봇 구조

- `campus_chatbot.py`가 전체 orchestration 담당
- `tool_router.py`가 label별 tool 호출
- 모든 tool은 `ToolResult` 공통 포맷으로 반환

### Slide 6. 답변 생성 방식

- tool 결과를 prompt context로 넣음
- Qwen3 GGUF llama.cpp backend 사용
- template guard를 LLM 입력 지침으로 넣어 위험 답변 방지
- 제출 JSON은 `user/model` 형식

### Slide 7. 실시간 조회와 fallback

- 기본은 live-first
- 실패 시 `fallback_corpus.json` 사용
- 네트워크/API 실패가 있어도 JSON 생성이 중단되지 않음

### Slide 8. 검증과 한계

- 대표 질문 39개 기준 문제 패턴 0건
- 실시간 API 값은 조회 시점에 따라 변동 가능
- 졸업요건은 학과/입학연도별 자료 보강이 계속 필요

---

## 6. 발표용 핵심 멘트

### 분류기 설명 멘트

이 프로젝트는 먼저 사용자의 질문을 5개 유형으로 분류합니다. 분류기는 문자 단위 TF-IDF와 LogisticRegression을 기본으로 사용했고, 한국어 표현 차이를 보완하기 위해 sentence-transformers 기반 semantic kNN 보정을 추가했습니다. 마지막으로 졸업, 식단, 학사일정, 버스처럼 오분류되면 답변 품질이 크게 떨어지는 질문은 high-signal rule로 한 번 더 보정했습니다.

### 답변 챗봇 설명 멘트

답변 챗봇은 LLM이 기억으로 바로 답하는 방식이 아니라, 분류된 라벨에 따라 공식 페이지나 API를 조회하는 tool을 먼저 실행합니다. tool 결과는 `ToolResult`라는 공통 형식으로 정리되고, 이 근거를 Qwen3 GGUF LLM prompt에 넣어 최종 답변을 생성합니다. 실시간 조회가 실패할 수 있기 때문에 저장된 fallback corpus도 함께 두고, fallback 근거 역시 LLM context로 넣어 평가나 발표 환경에서도 답변 생성을 이어가도록 만들었습니다.

### 마무리 멘트

결국 이 프로젝트의 핵심은 분류기와 답변 생성기를 분리한 것입니다. 분류기는 질문의 의도를 안정적으로 5개 라벨 중 하나로 정하고, 답변 챗봇은 그 라벨에 맞는 공식 근거를 가져와 LLM이 자연어로 정리하도록 구성했습니다.

---

## 7. 발표 시연 질문

분류기와 답변 챗봇 구조를 보여주기 좋은 질문:

```text
오늘 학생식당 메뉴 뭐야?
이번 학기 종강일 언제야?
최근 장학금 공지 알려줘
졸업자가진단은 어디서 확인해?
컴퓨터인공지능학부 졸업요건 알려줘
구암역에서 충남대 어떤 버스 타야 해?
충남대 정문에서 102번 버스 언제 와?
```

시연할 때 볼 부분:

- 질문이 어떤 label로 분류되는지
- 어떤 tool이 실행되는지
- tool이 성공했는지
- 답변 본문이 공식 근거 중심으로 나오는지
- 내부 debug 정보가 제출 답변 본문에 직접 노출되지 않는지
