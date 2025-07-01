from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from rag_chain import init_rag_chain, get_answer
import json, logging, time
from typing import Optional
from fastapi.middleware.cors import CORSMiddleware # CORS 미들웨어 임포트
import traceback


#로깅 설정
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("response_times.log"),  # 로그 파일로 저장
        logging.StreamHandler()  # 콘솔 출력
    ]
)
logger = logging.getLogger(__name__)


# FastAPI 앱 초기화
app = FastAPI(title="Recipe Chatbot API")

# CORS 설정
# !!! 중요: 여기에 'http://localhost:1234'를 추가해야 합니다. !!!
origins = [
    "http://localhost",
    "http://localhost:8080", 
    "http://localhost:5173", # Vue CLI 또는 Vite의 또 다른 일반적인 개발 서버 포트
    "http://localhost:1234", # 현재 프론트엔드가 실행되고 있는 포트
    # 프로덕션 환경에서는 실제 프론트엔드 도메인을 여기에 추가해야 합니다.
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"], # 모든 HTTP 메서드 (GET, POST 등) 허용
    allow_headers=["*"], # 모든 헤더 허용
)

# 요청 데이터 모델
class QuestionRequest(BaseModel):
    question: str


# RAG 체인 및 검색기 초기화 (앱 시작 시 한 번만)
try:
    rag_chain, ensemble_retriever = init_rag_chain()
except Exception as e:
    raise Exception(f"Failed to initialize RAG chain: {str(e)}")

# 루트 엔드포인트
@app.get("/")
async def read_root():
    return {"message": "Welcome to Recipe Chatbot API!"}

# 질문 처리 엔드포인트
@app.post("/ask")
async def ask_question(request: QuestionRequest):
    try:
        # 요청 시작 시간
        start_time = time.time()
        
        # RAG 체인 호출
        response_str = await get_answer(rag_chain, ensemble_retriever, request.question)
        
        # JSON 파싱
        # try:
        logger.info(response_str)
        logger.info("==============================")
        response_dict = json.loads(response_str)
        # except json.JSONDecodeError:
        #     raise HTTPException(status_code=500, detail="Invalid JSON response from RAG chain")
        
        # 응답 시간 계산
        response_time = time.time() - start_time
        logger.info(f"Question: {request.question}, Response time: {response_time:.2f} seconds")

        # 응답에 시간 추가
        response_dict["response_time"] = f"{response_time:.2f} seconds"

        return response_dict
    
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Error processing question: {str(e)}")

# 서버 실행
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)