import os
import json
import logging
import pandas as pd
from tqdm import tqdm
import torch
from datasets import Dataset
from langchain_community.embeddings import HuggingFaceEmbeddings
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_recall,
    context_precision,
)
# 사용자의 프로젝트 구조에 맞게 경로를 수정했습니다.
from rag_chain import init_rag_chain
# Ragas 평가에 사용할 Upstage LLM을 불러옵니다.
from langchain_upstage import ChatUpstage

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('evaluation/evaluate.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def main():
    """
    RAG 평가를 수행하는 메인 함수
    """
    logger.info("--- RAG 평가 스크립트 시작 ---")

    # 1. 평가 데이터셋 로드
    logger.info("[1/5] 평가 데이터셋 'evaluation/test_data.csv'를 로드합니다...")
    try:
        df = pd.read_csv("evaluation/test_data.csv")
        # Null 값이 있는 행은 제거하여 데이터 정합성을 보장합니다.
        df.dropna(subset=['question', 'ground_truth'], inplace=True)
        df['contexts'] = df['contexts'].apply(lambda x: eval(x) if isinstance(x, str) else x)
        logger.info(f"성공! {len(df)}개의 평가 데이터를 로드했습니다.")
    except FileNotFoundError:
        logger.error("오류: 'evaluation/test_data.csv' 파일을 찾을 수 없습니다.")
        return
    except Exception as e:
        logger.error(f"CSV 파일 로드 중 오류 발생: {e}")
        return

    # 2. RAG 체인 및 Retriever 초기화
    logger.info("[2/5] RAG 체인 및 Retriever 초기화를 시작합니다... (시간이 소요될 수 있습니다)")
    rag_chain, retriever = init_rag_chain()
    logger.info("성공! RAG 체인 및 Retriever 초기화를 완료했습니다.")


    # 3. 각 질문에 대한 답변 및 컨텍스트 생성
    logger.info("[3/5] 평가 데이터셋의 각 질문에 대해 답변과 컨텍스트를 생성합니다...")
    results = []
    # tqdm을 사용하여 루프 진행 상황을 시각적으로 표시합니다.
    for index, row in tqdm(df.iterrows(), total=df.shape[0], desc="  - 답변 생성 중"):
        if (index==10):
            break
        question = row['question']
        
        retrieved_docs = retriever.invoke(question)
        contexts = [doc.page_content for doc in retrieved_docs]
        
        generated_answer_str = rag_chain.invoke({
            "context": retrieved_docs,
            "question": question
        })
        
        try:
            answer_json = json.loads(generated_answer_str)
            if 'content' in answer_json and 'text' in answer_json['content']:
                 answer_text = answer_json['content']['text']
            elif 'content' in answer_json and 'steps' in answer_json['content']:
                 answer_text = " ".join([step['text'] for step in answer_json['content']['steps']])
            else:
                 answer_text = "답변을 추출할 수 없습니다."
        except (json.JSONDecodeError, KeyError) as e:
            logger.debug(f"JSON 파싱 오류: {e}, 원본 답변: {generated_answer_str}")
            answer_text = generated_answer_str

        results.append({
            "question": question,
            "answer": answer_text,
            "contexts": contexts,
            "ground_truth": row['ground_truth']
        })
    logger.info("성공! 모든 질문에 대한 답변 생성을 완료했습니다.")

    # 4. Ragas 평가 실행
    logger.info("[4/5] Ragas 평가를 시작합니다... (LLM 호출로 시간이 소요될 수 있습니다)")
    eval_dataset = Dataset.from_pandas(pd.DataFrame(results))

    # Ragas가 품질 평가에 사용할 LLM을 명시적으로 지정합니다.
    # 비용 효율적인 solar-1-mini-chat 모델을 사용합니다.
    ragas_llm = ChatUpstage(model_name="solar-mini")

    metrics = [
        faithfulness,
        answer_relevancy,
        context_recall,
        context_precision,
    ]

    # 임베딩 모델
    embedding_model = HuggingFaceEmbeddings(
        model_name="dragonkue/BGE-m3-ko",
        model_kwargs={"device": "cuda" if torch.cuda.is_available() else "cpu"}
    )

    # evaluate 함수에 llm과 embeddings를 직접 전달합니다.
    result = evaluate(
        dataset=eval_dataset,
        metrics=metrics,
        llm=ragas_llm,
        embeddings=embedding_model,
    )
    logger.info("성공! Ragas 평가가 완료되었습니다.")

    # 5. 결과 출력 및 저장
    logger.info("[5/5] 평가 결과를 출력하고 'evaluation/ragas_score.csv'에 저장합니다.")
    logger.info("[Ragas 평가 최종 점수]")
    logger.info(f"평가 결과: {result}")

    result_df = result.to_pandas()
    result_df.to_csv("evaluation/ragas_score.csv", index=False,  encoding="utf-8")
    logger.info("성공! 평가 결과가 'evaluation/ragas_score.csv' 파일에 저장되었습니다.")
    logger.info("--- 모든 평가 과정 종료 ---")


if __name__ == "__main__":
    main()
