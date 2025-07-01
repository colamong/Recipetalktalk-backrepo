# 나만의 AI 요리 비서: 레시피 및 식재료 활용 챗봇

서울 11팀에서 개발한 RAG(검색 증강 생성) 기반 AI 요리 챗봇 서비스입니다. 사용자가 보유한 식재료를 기반으로 맞춤형 레시피를 추천하고, 해당 요리의 영양 정보를 한 번에 제공합니다.

### 배포된 서버
- [Fly.io 서버](https://back-repo.fly.dev/) : 초기 접속시 시간 소요 (약 1~2분)

## 🍳 서비스 개요

- **서비스명**: 나만의 AI 요리 비서: 레시피 및 식재료 활용 챗봇
- **목표**: 식재료를 효율적으로 활용하여 요리 과정의 번거로움을 줄이고, 건강한 식생활을 돕는 대화형 AI 서비스
- **타겟 사용자**: 1인 가구, 자취생, 주부, 건강 및 식단 관리에 관심이 많은 사용자

## ✨ 주요 기능

- 🥘 **식재료 기반 레시피 추천**: 냉장고 속 재료로 만들 수 있는 요리 추천
- 📊 **영양 정보 제공**: 요리별 칼로리, 단백질, 지방, 탄수화물, 나트륨 등 상세 영양 정보
- 🔍 **지능형 검색**: RAG 파이프라인을 통한 정확하고 빠른 답변 생성
- 💬 **자연스러운 대화**: JSON 형태로 구조화된 친근한 챗봇 응답

## 🛠 기술 스택

- **Backend**: FastAPI, Python 3.11
- **AI/ML**: LangChain, Upstage Solar-Pro LLM
- **Vector DB**: Pinecone
- **Embedding**: BGE-m3-ko (Korean optimized)
- **Retrieval**: Dense Retrieval (MMR)
- **Evaluation**: RAGAS

## 📁 프로젝트 구조

```
recipe_chatbot_api/
├── main.py              # FastAPI 메인 애플리케이션
├── rag_chain.py         # RAG 체인 초기화 및 답변 생성 로직
├── requirements.txt     # 의존성 목록
├── docs/
│   └── 보고서.txt       # RAG 파이프라인 구축 프로세스 보고서
├── evaluation/
│   ├── __init__.py      # 패키지 초기화 파일
│   ├── evaluate.py      # RAGAS 평가 스크립트
│   ├── test_data.csv    # 평가용 테스트 데이터
│   ├── ragas_score.csv  # 평가 결과
│   └── requirements.txt # 평가용 의존성
└── .github/workflows/
    └── ragas-evaluation.yml # CI/CD 평가 파이프라인
```

## 🚀 설치 및 실행

### 1. 환경 설정
```bash
# Python 환경 생성
conda create -n ai_cooking_assistant python=3.11.13
conda activate ai_cooking_assistant

# 의존성 설치
pip install -r requirements.txt
```

### 2. 환경변수 설정
`.env` 파일을 생성하고 다음 API 키들을 설정하세요:
```env
UPSTAGE_API_KEY=your_upstage_api_key
PINECONE_API_KEY=your_pinecone_api_key
```

### 3. 서버 실행

#### 방법 1: 직접 실행
```bash
uvicorn main:app --reload
```

#### 방법 2: Docker 실행
```bash
# Docker 이미지 빌드
docker build -t recipe-chatbot .

# 컨테이너 실행
docker run -p 8000:8000 --env-file .env recipe-chatbot
```

서버가 실행되면 http://localhost:8000 에서 API를 사용할 수 있습니다.

## 📡 API 사용법

### 기본 엔드포인트
- `GET /`: 서비스 상태 확인
- `POST /ask`: 질문 및 답변 요청

### 요청 예시
```bash
curl -X POST "http://localhost:8000/ask" \
     -H "Content-Type: application/json" \
     -d '{"question": "냉장고에 닭가슴살이랑 양파 있는데 뭐 만들 수 있어?"}'
```

### 응답 형태
```json
{
  "author": "bot",
  "type": "ingredients_response",
  "content": {
    "title": "추천 요리 목록",
    "recommendation": [
      {
        "menu": "1. 닭가슴살 볶음",
        "ingredients": "닭가슴살, 양파, 마늘, 간장, 후춧가루"
      }
    ],
    "text": "🍽️ 마음에 드는 메뉴의 레시피를 찾아보세요",
    "actions": ["추천 요리 더보기", "처음으로"]
  },
  "response_time": "1.23 seconds"
}
```

## 🔧 RAG 파이프라인 구조

### 데이터 소스
- **조리식품 레시피 DB API** (식품의약품안전처)
- **식품영양성분 DB API** (식품의약품안전처)

### 파이프라인 구성
1. **데이터 전처리**: 2000자 기준 청크 분할, 512 토큰 단위 처리
2. **벡터화**: BGE-m3-ko 모델을 사용한 1024차원 임베딩
3. **벡터 저장**: Pinecone 벡터 데이터베이스
4. **검색**: Dense Retrieval (MMR 방식, k=3)
5. **생성**: Upstage Solar-Pro 모델을 사용한 답변 생성

## 📊 성능 평가 결과

RAGAS 평가 지표를 통한 성능 측정 결과:

| 메트릭 | 점수 | 설명 |
|--------|------|------|
| **Context Precision** | 0.60 | 검색된 컨텍스트 중 정답 생성에 사용된 유효 정보 비율 |
| **Context Recall** | 0.80 | 정답 생성에 필요한 모든 정보가 검색된 컨텍스트에 포함된 정도 |
| **Faithfulness** | 0.85 | 답변이 제공된 컨텍스트 정보에 충실한 정도 |
| **Answer Relevancy** | 0.82 | 생성된 답변과 사용자 질문 의도의 부합성 |

### 정성 평가
- **정확성**: 90% 정확한 답변 생성 (복잡한 조리 과정에서 10% 부정확)
- **관련성**: 95% 관련성 있는 답변 (5% 불필요한 정보 포함)
- **명확성**: 100% 문법적으로 정확하고 명확한 표현

## 🔄 평가 자동화

GitHub Actions를 통한 지속적 평가 시스템:
```bash
# 로컬에서 평가 실행
pip install -r evaluation/requirements.txt
python -m evaluation.evaluate
```

평가 결과는 `evaluation/ragas_score.csv`에 저장됩니다.

## 🚀 배포

### Fly.io 배포
프로덕션 환경에서는 Fly.io를 통해 배포됩니다:

```bash
# Fly CLI 설치 (https://fly.io/docs/getting-started/installing-flyctl/)
# Fly.io 계정 생성 및 로그인
fly auth login

# 애플리케이션 배포
fly deploy
```

배포 설정은 `fly.toml` 파일에서 관리됩니다.

## 🎯 향후 발전 방향

- **Reranker 적용**: 검색된 문서의 순위 재조정으로 컨텍스트 관련성 극대화
- **평가 시스템 고도화**: DeepEval 등 추가 평가 지표 도입
- **사용자 피드백 반영**: 실제 사용자 피드백을 통한 RAG 파이프라인 개선
- **다양한 식단 지원**: 알레르기, 종교적 제약 등을 고려한 맞춤형 추천