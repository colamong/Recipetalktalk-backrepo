# 레시피 톡톡: 레시피 및 식재료 활용 챗봇

서울 11팀에서 개발한 RAG(검색 증강 생성) 기반 AI 요리 챗봇 서비스입니다. 사용자가 보유한 식재료를 기반으로 맞춤형 레시피를 추천하고, 해당 요리의 영양 정보를 한 번에 제공합니다.

### 배포된 서버
- [Fly.io 서버](https://back-repo.fly.dev/) : 초기 접속시 시간 소요 (약 1~2분)

## 🍳 서비스 개요

- **서비스명**: 레시피 톡톡: 레시피 및 식재료 활용 챗봇
- **목표**: 식재료를 효율적으로 활용하여 요리 과정의 번거로움을 줄이고, 건강한 식생활을 돕는 대화형 AI 서비스
- **타겟 사용자**: 1인 가구, 자취생, 주부, 건강 및 식단 관리에 관심이 많은 사용자

## ✨ 주요 기능

- 🥘 **식재료 기반 레시피 추천**: 냉장고 속 재료로 만들 수 있는 요리 추천
- 📊 **영양 정보 제공**: 요리별 칼로리, 단백질, 지방, 탄수화물, 나트륨 등 상세 영양 정보
- 🔍 **지능형 검색**: RAG 파이프라인을 통한 정확하고 빠른 답변 생성
- 💬 **자연스러운 대화**: JSON 형태로 구조화된 친근한 챗봇 응답
- 🌐 **스마트 Fallback**: 내부 DB에서 찾을 수 없는 정보는 웹 검색으로 자동 보완
- 📝 **프롬프트 버전 관리**: LangSmith Hub를 통한 프롬프트 체계적 관리

## 🛠 기술 스택

### Core Backend
- **Backend**: FastAPI, Python 3.11
- **AI/ML**: LangChain, Upstage Solar-Pro LLM
- **Vector DB**: Pinecone
- **Embedding**: BGE-m3-ko (Korean optimized)
- **Retrieval**: Dense Retrieval (MMR)
- **Evaluation**: RAGAS

### AI/ML 고급 기능
- **프롬프트 관리**: LangSmith Hub (프롬프트 버전 관리)
- **Fallback 검색**: DuckDuckGo + Firecrawl (웹 크롤링)
- **웹 스크래핑**: BeautifulSoup4 (HTML 파싱), requests (HTTP 요청)
- **JSON 파싱**: 구조화된 응답 처리

### 배포 & 인프라
- **컨테이너화**: Docker (멀티스테이지 빌드)
- **오케스트레이션**: Docker Compose
- **웹서버**: Nginx (리버스 프록시)
- **클라우드**: Fly.io, AWS EC2
- **보안**: Non-root 사용자, 읽기 전용 파일시스템

### 성능 최적화
- **의존성 최적화**: PyTorch CPU 버전, 최적화된 requirements
- **빌드 최적화**: 멀티스테이지 Docker 빌드
- **캐싱**: Docker layer 캐싱, pip wheel 캐싱

## 📁 프로젝트 구조

```
back_repo/
├── main.py              # FastAPI 메인 애플리케이션
├── rag_chain.py         # RAG 체인 초기화 및 답변 생성 로직
├── requirements.txt     # 기본 의존성 목록
├── Dockerfile          # 개발용 Docker 설정
├── fly.toml            # Fly.io 배포 설정
├── aws/                # AWS 배포 관련 파일
│   ├── Dockerfile      # 프로덕션 최적화 Docker 설정
│   ├── docker-compose.yml # 멀티 컨테이너 오케스트레이션
│   ├── requirements-optimized.txt # 프로덕션 최적화 의존성
│   └── README.md       # AWS 배포 가이드
├── evaluation/         # RAG 성능 평가
│   ├── __init__.py      # 패키지 초기화 파일
│   ├── evaluate.py      # RAGAS 평가 스크립트
│   ├── test_data.csv    # 평가용 테스트 데이터
│   ├── evaluate.log     # 평가 실행 로그
│   └── requirements.txt # 평가용 의존성
├── logs/               # 애플리케이션 로그 디렉토리
└── response_times.log  # API 응답 시간 로그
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
# 필수 API 키
UPSTAGE_API_KEY=your_upstage_api_key
PINECONE_API_KEY=your_pinecone_api_key

# LangSmith 프롬프트 관리 (필수)
LANGSMITH_API_KEY=your_langsmith_api_key

# Firecrawl 웹 크롤링 (선택사항 - fallback 기능)
FIRECRAWL_API_KEY=your_firecrawl_api_key
```

### 3. 서버 실행

#### 방법 1: 직접 실행
```bash
uvicorn main:app --reload
```

#### 방법 2: Docker 실행 (개발용)
```bash
# Docker 이미지 빌드
docker build -t recipe-chatbot .

# 컨테이너 실행
docker run -p 8000:8000 --env-file .env recipe-chatbot
```

#### 방법 3: Docker 실행 (프로덕션 최적화)
```bash
# AWS 최적화 Dockerfile 사용
cp ./aws/Dockerfile ./Dockerfile
cp ./aws/requirements-optimized.txt ./requirements-optimized.txt

# 최적화된 이미지 빌드 (멀티스테이지)
docker build -t recipe-chatbot-prod .

# 프로덕션 컨테이너 실행
docker run -p 8000:8000 --env-file .env \
  --user 1000:1000 \
  --read-only \
  --tmpfs /tmp \
  recipe-chatbot-prod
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
5. **프롬프트 관리**: LangSmith Hub에서 프롬프트 pull
6. **생성**: Upstage Solar-Pro 모델을 사용한 JSON 구조화 답변 생성
7. **Fallback**: 내부 DB 실패 시 DuckDuckGo + Firecrawl 웹 검색 자동 실행

## 🌊 시스템 아키텍처 Flow

### 전체 처리 흐름
```mermaid
graph TD
    A[사용자 질문] --> B[FastAPI 서버<br/>main.py]
    B --> C{RAG 체인 초기화됨?}
    C -->|No| D[init_rag_chain<br/>rag_chain.py]
    C -->|Yes| E[기존 RAG 체인 사용]
    D --> F[BGE-m3-ko 임베딩 모델 로드]
    F --> G[Pinecone 벡터스토어 연결]
    G --> H[Upstage Solar-Pro LLM 초기화]
    H --> I[LangSmith Hub 프롬프트 로드]
    I --> J[RAG 체인 구성]
    E --> K[get_answer 함수 호출]
    J --> K
    
    K --> L[1단계: 벡터 검색]
    L --> M[Dense Retriever<br/>MMR 방식, k=10]
    M --> N[검색 결과 있음?]
    N -->|Yes| O[LLM 1차 응답 생성]
    N -->|No| P[빈 결과로 1차 응답 생성]
    
    O --> Q{응답 성공?}
    P --> Q
    Q -->|Yes| R[JSON 파싱 및 검증]
    Q -->|No| S[2단계: 웹 검색 Fallback]
    
    S --> T[recipe_web_fallback 호출]
    T --> U[1. 만개의레시피 우선 검색]
    U --> V{만개의레시피 결과 있음?}
    V -->|Yes| W[BeautifulSoup 크롤링]
    V -->|No| X[2. DuckDuckGo + Firecrawl 검색]
    
    W --> Y[크롤링 성공?]
    X --> Z[DuckDuckGo 검색 실행]
    Z --> AA[상위 3개 사이트 Firecrawl 크롤링]
    AA --> Y
    
    Y -->|Yes| BB[웹 검색 결과와 기존 결과 결합]
    Y -->|No| CC[실패 응답 생성]
    BB --> DD[LLM 2차 응답 생성]
    DD --> EE[웹 검색 출처 표시 추가]
    
    R --> FF[응답 시간 계산]
    EE --> FF
    CC --> FF
    FF --> GG[JSON 응답 반환]
    GG --> HH[사용자에게 응답 전송]
```

### 핵심 컴포넌트별 역할

#### 1. main.py (API 서버)
- FastAPI 기반 REST API 서버
- CORS 설정 및 요청/응답 처리
- Lazy-loading으로 RAG 체인 초기화
- 응답 시간 로깅

#### 2. rag_chain.py (RAG 엔진)
- **init_rag_chain()**: RAG 체인 초기화
  - BGE-m3-ko 임베딩 모델 로드
  - Pinecone 벡터스토어 연결
  - Upstage Solar-Pro LLM 설정
  - LangSmith Hub 프롬프트 관리
  
- **get_answer()**: 답변 생성 메인 로직
  - 벡터 검색 → LLM 응답 → 웹 검색 fallback
  - 3단계 검색 전략으로 답변 품질 보장

#### 3. 웹 검색 Fallback 시스템
- **recipe_web_fallback()**: 레시피 전용 웹 검색
  - 만개의레시피 우선 검색
  - DuckDuckGo + Firecrawl 보조 검색
  - 레시피 사이트 우선순위 정렬

### 검색 전략 (3단계)
1. **벡터 검색**: Pinecone DB에서 유사도 기반 검색
2. **만개의레시피**: 전용 레시피 사이트 크롤링
3. **웹 검색**: DuckDuckGo + Firecrawl 범용 검색

### 응답 형태
- JSON 구조화된 응답 (author, type, content)
- 응답 시간 및 출처 정보 포함
- 사용자 친화적 액션 버튼 제공

## 📊 성능 평가 결과

RAGAS 평가 지표를 통한 성능 측정 결과:

| 메트릭 | 점수 | 설명 |
|--------|------|------|
| **Context Precision** | 0.91 | 검색된 컨텍스트 중 정답 생성에 사용된 유효 정보 비율 |
| **Context Recall** | 0.92 | 정답 생성에 필요한 모든 정보가 검색된 컨텍스트에 포함된 정도 |
| **Faithfulness** | 0.75 | 답변이 제공된 컨텍스트 정보에 충실한 정도 |
| **Answer Relevancy** | 0.45 | 생성된 답변과 사용자 질문 의도의 부합성 |

### 정성 평가
- **유용성 (Usefulness)**: 정상 작동 시에는 저나트륨 조리법, 재료 처리 방법 등 실용적인 요리 정보를 제공합니다. 예를 들어 "영양 달걀찜의 데친 재료 준비 과정" 질문에 대해 "죽순은 빗살을 살려 썰고, 밤은 4등분하며, 끓는 물에 은행, 죽순, 밤, 새우 순으로 데친다"는 구체적이고 단계별 지침을 제공했습니다. 하지만 전체 응답의 약 18%에서 "답변을 추출할 수 없습니다"라는 무의미한 응답으로 인해 사용자에게 실질적 도움을 주지 못했습니다.

- **완결성 (Completeness)**: 관련 정보 검색 능력은 93%로 우수하며, 수집된 정보의 정확성도 95%로 매우 높습니다. 또한 성공적인 답변 케이스에서는 질문이 요구하는 모든 요소를 빠짐없이 다루고 있습니다. 달걀찜 예시에서 단순히 "데친다"로 끝나지 않고, 각 재료의 구체적 처리법(죽순의 빗살 썰기, 밤의 4등분, 표고버섯 불리기), 데치는 순서, 그리고 후처리까지(은행 껍질 제거, 새우 머리/껍질 제거) 완전한 프로세스를 제시했습니다.

- **어조 및 스타일 (Tone & Style)**: 성공 케이스에서는 전문적이면서도 접근하기 쉬운 요리 지도서 같은 톤을 잘 구현했습니다. "빗살을 살려 썰고", "미지근한 물에 불려" 같은 표현은 요리 전문 용어를 적절히 사용하면서도 일반인이 이해하기 쉽게 설명했습니다. 명령조가 아닌 서술형으로 부드럽게 전달하여 AI 요리 비서다운 친근함을 유지했습니다. 단계별 설명도 논리적 흐름으로 구성되어 읽기 편합니다.

- **안전성 (Safety)**:  식품 안전 측면이 잘 고려되었습니다. 데치는 순서를 "은행, 죽순, 밤, 새우 순"으로 명시한 것은 각 재료별 적정 조리 시간을 고려한 안전한 순서입니다. 새우의 경우 "머리와 껍질 제거"를 명확히 지시하여 위생적 처리를 강조했고, 표고버섯을 "미지근한 물에 불려" 사용하라는 지침도 올바른 식재료 처리법입니다. 위험하거나 부적절한 조리 방법은 전혀 제시하지 않았습니다.

## 🔄 평가 자동화

GitHub Actions를 통한 지속적 평가 시스템:
```bash
# 로컬에서 평가 실행
pip install -r evaluation/requirements.txt
python -m evaluation.evaluate
```

평가 결과는 `evaluation/ragas_score.csv`에 저장됩니다.

## 🚀 배포

### 1. Fly.io 배포
프로덕션 환경에서는 Fly.io를 통해 배포됩니다:

```bash
# Fly CLI 설치 (https://fly.io/docs/getting-started/installing-flyctl/)
# Fly.io 계정 생성 및 로그인
fly auth login

# 애플리케이션 배포
fly deploy
```

배포 설정은 `fly.toml` 파일에서 관리됩니다.

### 2. AWS 배포 (Docker Compose)
프로덕션급 AWS 환경에서는 Docker Compose를 통해 배포할 수 있습니다:

#### 사전 요구사항
- Docker와 Docker Compose가 설치된 AWS EC2 인스턴스
- 충분한 메모리 (최소 4GB 권장)
- 포트 80, 8000이 열려있어야 함

#### 배포 단계

1. **레포지토리 클론**
```bash
# back_repo와 front_repo를 같은 디렉토리에 클론
git clone [back_repo_url]
git clone [front_repo_url]
```

2. **AWS 배포 파일 설정**
```bash
# docker-compose.yml 복사
cp ./back_repo/aws/docker-compose.yml ./docker-compose.yml

# 최적화된 Dockerfile 복사 (덮어쓰기)
cp ./back_repo/aws/Dockerfile ./back_repo/Dockerfile

# 최적화된 requirements 복사
cp ./back_repo/aws/requirements-optimized.txt ./back_repo/requirements-optimized.txt
```

3. **환경변수 설정**
```bash
# .env 파일 생성
echo "UPSTAGE_API_KEY=your_upstage_api_key" > .env
echo "PINECONE_API_KEY=your_pinecone_api_key" >> .env
echo "LANGSMITH_API_KEY=your_langsmith_api_key" >> .env
echo "FIRECRAWL_API_KEY=your_firecrawl_api_key" >> .env
```

4. **배포 실행**
```bash
# Docker Compose로 전체 시스템 배포
docker-compose up -d

# 로그 확인
docker-compose logs -f

# 상태 확인
docker-compose ps
```

#### AWS 배포 장점
- **프로덕션 최적화**: 멀티스테이지 Docker 빌드로 이미지 크기 최소화
- **보안 강화**: non-root 사용자로 컨테이너 실행
- **의존성 최적화**: CPU 전용 PyTorch 및 최적화된 requirements 사용
- **헬스체크**: 자동 컨테이너 상태 모니터링
- **로드밸런싱**: Nginx를 통한 리버스 프록시 및 정적 파일 서빙

## 🎯 향후 발전 방향

- **Reranker 적용**: 검색된 문서의 순위 재조정으로 컨텍스트 관련성 극대화
- **평가 시스템 고도화**: DeepEval 등 추가 평가 지표 도입
- **사용자 피드백 반영**: 실제 사용자 피드백을 통한 RAG 파이프라인 개선
- **다양한 식단 지원**: 알레르기, 종교적 제약 등을 고려한 맞춤형 추천