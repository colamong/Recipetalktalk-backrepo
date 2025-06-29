# back_repo
```
recipe_chatbot_api/
├── main.py              # FastAPI 메인 애플리케이션
├── rag_chain.py         # RAG 체인 초기화 로직 (RAG_ensemble.ipynb 기반)
└── requirements.txt     # 의존성 목록
```

## 실행 방법
```
conda create -n my_python_project python=3.11.13
conda activate my_python_project
pip install -r requirements.txt
uvicorn main:app --reload
```
