# AGENTS.md

## 프로젝트 지침

- 공통 RAG 로직은 반드시 `src/` 아래에 둔다.
- `colab_run.ipynb`, `server_run.py`는 얇은 wrapper로 유지하고, 크롤링/인덱싱/검색/프롬프트/LLM 호출 로직을 복사하지 않는다.
- 모델, 프롬프트, chunking, retrieval 설정은 `.env`/`src.config`를 통해 공유한다.
- Colab과 서버 실행 경로는 UI/서버 wrapper만 다르고 동일한 `src.rag.answer()`를 사용해야 한다.
- 새 설정을 추가하면 `.env.example`과 `README.md`를 함께 갱신한다.
- 크롤러는 `ALLOWED_DOMAIN_SUFFIX=cnu.ac.kr` 하위 공개 페이지와 robots.txt를 준수한다.
- 로그인/포털 내부/웹메일/개인정보 입력 가능 페이지/세션 URL/무한 검색·캘린더 URL은 제외한다.
- 답변은 제공된 RAG context만 근거로 하며, 근거 부족 시 모른다고 답하게 한다.
- 15GB VRAM을 넘기는 대형 모델을 기본값으로 두지 않는다.
