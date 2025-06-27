from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from rag_chain import init_rag_chain, get_answer
import json
from typing import Optional

# FastAPI 앱 초기화
app = FastAPI(title="Recipe Chatbot API")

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
        # RAG 체인 호출
        response_str = get_answer(rag_chain, ensemble_retriever, request.question)
        
        # JSON 파싱
        try:
            response_dict = json.loads(response_str)
        except json.JSONDecodeError:
            raise HTTPException(status_code=500, detail="Invalid JSON response from RAG chain")

        return response_dict
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing question: {str(e)}")

# 서버 실행
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)