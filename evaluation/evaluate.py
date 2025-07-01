import os
import sys
import json
import logging
import pandas as pd
from tqdm import tqdm
import torch
import time
from datasets import Dataset
from langchain_community.embeddings import HuggingFaceEmbeddings
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_recall,
    context_precision,
)
from langchain_core.exceptions import LangChainException

# 환경변수 설정 - tokenizers 병렬 처리 경고 제거
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# 상위 디렉토리의 모듈 import를 위한 경로 추가
sys.path.append('..')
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

# 배치 처리 설정
BATCH_SIZE = int(os.getenv('EVAL_BATCH_SIZE', '10'))  # 배치 크기
BATCH_DELAY = float(os.getenv('EVAL_BATCH_DELAY', '2.0'))  # 배치 간 대기 시간(초)
MAX_RETRIES = int(os.getenv('EVAL_MAX_RETRIES', '3'))  # 최대 재시도 횟수
RETRY_DELAY = float(os.getenv('EVAL_RETRY_DELAY', '1.0'))  # 초기 재시도 대기 시간(초)
# Ragas 평가용 배치 설정 - 429 오류 방지를 위해 매우 보수적으로 설정
RAGAS_BATCH_SIZE = int(os.getenv('RAGAS_BATCH_SIZE', '3'))  # Ragas 평가 배치 크기 (1개씩 처리)
RAGAS_BATCH_DELAY = float(os.getenv('RAGAS_BATCH_DELAY', '8.0'))  # Ragas 배치 간 대기 시간(초) - 증가
RETRY_DELAY_429 = float(os.getenv('RETRY_DELAY_429', '10.0'))  # 429 오류 시 대기 시간(초)

def main():
    """
    RAG 평가를 수행하는 메인 함수
    """
    logger.info("--- RAG 평가 스크립트 시작 ---")

    # 1. 평가 데이터셋 로드
    logger.debug("[1/5] 평가 데이터셋 'evaluation/test_data.csv'를 로드합니다...")
    try:
        df = pd.read_csv("evaluation/test_data.csv")
        # Null 값이 있는 행은 제거하여 데이터 정합성을 보장합니다.
        df.dropna(subset=['question', 'ground_truth'], inplace=True)
        df['contexts'] = df['contexts'].apply(lambda x: eval(x) if isinstance(x, str) else x)
        logger.debug(f"성공! {len(df)}개의 평가 데이터를 로드했습니다.")
    except FileNotFoundError:
        logger.error("오류: 'evaluation/test_data.csv' 파일을 찾을 수 없습니다.")
        return
    except Exception as e:
        logger.error(f"CSV 파일 로드 중 오류 발생: {e}")
        return

    # 2. RAG 체인 및 Retriever 초기화
    logger.debug("[2/5] RAG 체인 및 Retriever 초기화를 시작합니다... (시간이 소요될 수 있습니다)")
    rag_chain, retriever = init_rag_chain()
    logger.debug("성공! RAG 체인 및 Retriever 초기화를 완료했습니다.")


    # 3. 각 질문에 대한 답변 및 컨텍스트 생성 (배치 처리)
    logger.debug("[3/5] 평가 데이터셋의 각 질문에 대해 답변과 컨텍스트를 생성합니다... (배치 처리)")
    logger.debug(f"배치 크기: {BATCH_SIZE}, 배치 간 대기 시간: {BATCH_DELAY}초")
    
    results = []
    
    # 데이터를 배치로 분할
    total_questions = len(df)
    # df_limited = df
    if total_questions > 100:  # 기존 제한 유지
        total_questions = 100
        df_limited = df.head(100)
    else:
        df_limited = df
    
    batches = []
    for i in range(0, total_questions, BATCH_SIZE):
        batch = df_limited.iloc[i:i+BATCH_SIZE]
        batches.append(batch)
    
    logger.debug(f"총 {len(batches)}개 배치로 처리 예정 (총 {total_questions}개 질문)")
    
    # 배치별 처리
    for batch_idx, batch in enumerate(batches):
        logger.debug(f"배치 {batch_idx + 1}/{len(batches)} 처리 중...")
        
        batch_results = process_batch_with_retry(batch, rag_chain, retriever, batch_idx)
        results.extend(batch_results)
        
        # 마지막 배치가 아닌 경우 대기
        if batch_idx < len(batches) - 1:
            logger.debug(f"다음 배치 처리를 위해 {BATCH_DELAY}초 대기 중...")
            time.sleep(BATCH_DELAY)
    
    logger.debug(f"성공! 모든 질문에 대한 답변 생성을 완료했습니다. (총 {len(results)}개 결과)")

    # 4. Ragas 평가 실행 (배치 처리)
    logger.debug("[4/5] Ragas 평가를 시작합니다... (배치 처리로 LLM 호출)")
    logger.debug(f"Ragas 배치 크기: {RAGAS_BATCH_SIZE}, 배치 간 대기 시간: {RAGAS_BATCH_DELAY}초")
    
    # Ragas가 품질 평가에 사용할 LLM을 명시적으로 지정합니다.
    # 비용 효율적인 solar-1-mini-chat 모델을 사용하며, 레이트 리미트 대응 설정 추가
    ragas_llm = ChatUpstage(
        model_name="solar-pro",
        request_timeout=60,  # 타임아웃 증가
        max_retries=5,       # 재시도 횟수 증가
        temperature=0        # 일관성을 위해 0으로 설정
    )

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
    
    # 배치별로 Ragas 평가 수행
    ragas_results_df = perform_ragas_evaluation_in_batches(
        results, metrics, ragas_llm, embedding_model
    )
    
    if ragas_results_df is None:
        logger.error("Ragas 평가가 실패했습니다. 프로그램을 종료합니다.")
        return
        
    logger.debug("성공! Ragas 평가가 완료되었습니다.")

    # 5. 결과 출력 및 저장
    logger.debug("[5/5] 평가 결과를 출력하고 'evaluation/ragas_score.csv'에 저장합니다.")
    logger.info("[Ragas 평가 최종 점수]")
    
    # 평가 메트릭 평균 출력
    metric_columns = ['faithfulness', 'answer_relevancy', 'context_recall', 'context_precision']
    avg_scores = {}
    for metric in metric_columns:
        if metric in ragas_results_df.columns:
            avg_scores[metric] = ragas_results_df[metric].mean()
    
    logger.info(f"평가 결과 (avg): {avg_scores}")

    ragas_results_df.to_csv("evaluation/ragas_score.csv", index=False,  encoding="utf-8")
    logger.debug("성공! 평가 결과가 'evaluation/ragas_score.csv' 파일에 저장되었습니다.")
    logger.info("--- 모든 평가 과정 종료 ---")


def perform_ragas_evaluation_in_batches(results, metrics, ragas_llm, embedding_model):
    """
    Ragas 평가를 배치 단위로 수행하며, 각 메트릭을 순차적으로 처리합니다.
    """
    logger.debug(f"총 {len(results)}개 결과를 {RAGAS_BATCH_SIZE}개씩 배치로 평가합니다. (메트릭 순차 처리)")
    
    # 결과를 배치로 분할
    all_batch_results = []
    
    for i in range(0, len(results), RAGAS_BATCH_SIZE):
        batch_results = results[i:i+RAGAS_BATCH_SIZE]
        batch_num = i // RAGAS_BATCH_SIZE + 1
        total_batches = (len(results) + RAGAS_BATCH_SIZE - 1) // RAGAS_BATCH_SIZE
        
        logger.debug(f"Ragas 배치 {batch_num}/{total_batches} 평가 중... ({len(batch_results)}개 항목)")
        
        # 각 메트릭을 순차적으로 처리
        batch_scores = {}
        batch_dataset = Dataset.from_pandas(pd.DataFrame(batch_results))
        
        metric_names = ['faithfulness', 'answer_relevancy', 'context_recall', 'context_precision']
        
        for metric_idx, metric in enumerate(metrics):
            metric_name = metric_names[metric_idx]
            logger.debug(f"  메트릭 {metric_idx + 1}/4: {metric_name} 평가 중...")
            
            # 각 메트릭에 대해 재시도 로직 적용
            metric_success = False
            for attempt in range(MAX_RETRIES):
                try:
                    # 한 번에 하나의 메트릭만 평가
                    single_metric_result = evaluate(
                        dataset=batch_dataset,
                        metrics=[metric],  # 단일 메트릭만 전달
                        llm=ragas_llm,
                        embeddings=embedding_model,
                    )
                    
                    # 결과를 저장
                    metric_df = single_metric_result.to_pandas()
                    if metric_name in metric_df.columns:
                        batch_scores[metric_name] = metric_df[metric_name].tolist()
                    else:
                        batch_scores[metric_name] = [0.0] * len(batch_results)
                    
                    logger.debug(f"    {metric_name} 평가 완료")
                    metric_success = True
                    break
                    
                except Exception as e:
                    error_msg = str(e)
                    if "429" in error_msg or "Too Many Requests" in error_msg:
                        wait_time = RETRY_DELAY_429
                        logger.warning(f"    429 오류 발생 - {wait_time}초 대기 후 재시도 ({attempt + 1}/{MAX_RETRIES})")
                        time.sleep(wait_time)
                    else:
                        wait_time = RETRY_DELAY * (2 ** attempt)
                        logger.warning(f"    {metric_name} 평가 오류 - {wait_time}초 대기 후 재시도 ({attempt + 1}/{MAX_RETRIES}): {e}")
                        time.sleep(wait_time)
            
            if not metric_success:
                logger.error(f"    {metric_name} 평가 실패 - 기본값 0.0 사용")
                batch_scores[metric_name] = [0.0] * len(batch_results)
            
            # 메트릭 간 대기 시간
            if metric_idx < len(metrics) - 1:  # 마지막 메트릭이 아닌 경우
                logger.debug(f"    다음 메트릭을 위해 3초 대기...")
                time.sleep(3.0)
        
        # 배치 결과 결합
        batch_df = pd.DataFrame({
            'question': [item['question'] for item in batch_results],
            'answer': [item['answer'] for item in batch_results],
            'contexts': [item['contexts'] for item in batch_results],
            'ground_truth': [item['ground_truth'] for item in batch_results],
            'faithfulness': batch_scores.get('faithfulness', [0.0] * len(batch_results)),
            'answer_relevancy': batch_scores.get('answer_relevancy', [0.0] * len(batch_results)),
            'context_recall': batch_scores.get('context_recall', [0.0] * len(batch_results)),
            'context_precision': batch_scores.get('context_precision', [0.0] * len(batch_results))
        })
        
        all_batch_results.append(batch_df)
        logger.debug(f"배치 {batch_num} 평가 완료")
        
        # 마지막 배치가 아닌 경우 대기
        if i + RAGAS_BATCH_SIZE < len(results):
            logger.debug(f"다음 Ragas 배치를 위해 {RAGAS_BATCH_DELAY}초 대기 중...")
            time.sleep(RAGAS_BATCH_DELAY)
    
    # 모든 배치 결과를 결합
    if all_batch_results:
        combined_df = pd.concat(all_batch_results, ignore_index=True)
        logger.debug(f"모든 배치 평가 완료. 총 {len(combined_df)}개 결과 생성")
        return combined_df
    else:
        logger.error("모든 Ragas 배치 평가가 실패했습니다.")
        return None


def process_batch_with_retry(batch, rag_chain, retriever, batch_idx):
    """
    배치 처리를 수행하고 재시도 로직을 적용합니다.
    """
    batch_results = []
    
    for index, row in tqdm(batch.iterrows(), total=len(batch), desc=f"  배치 {batch_idx + 1} 처리 중"):
        question = row['question']
        
        # 재시도 로직 적용
        for attempt in range(MAX_RETRIES):
            try:
                # 문서 검색
                retrieved_docs = retriever.invoke(question)
                contexts = [doc.page_content for doc in retrieved_docs]
                
                # RAG 체인 호출
                generated_answer_dict = rag_chain.invoke({
                    "context": retrieved_docs,
                    "question": question
                })
                
                # JSON 파싱 - rag_chain now returns a dict directly, not a JSON string
                try:
                    if isinstance(generated_answer_dict, dict):
                        if 'content' in generated_answer_dict and 'text' in generated_answer_dict['content']:
                             answer_text = generated_answer_dict['content']['text']
                        elif 'content' in generated_answer_dict and 'steps' in generated_answer_dict['content']:
                             answer_text = " ".join([step['text'] for step in generated_answer_dict['content']['steps']])
                        else:
                             answer_text = "답변을 추출할 수 없습니다."
                    else:
                        # Fallback for unexpected format
                        answer_text = str(generated_answer_dict)
                except (KeyError, TypeError) as e:
                    logger.debug(f"답변 추출 오류: {e}, 원본 답변: {generated_answer_dict}")
                    answer_text = str(generated_answer_dict)

                batch_results.append({
                    "question": question,
                    "answer": answer_text,
                    "contexts": contexts,
                    "ground_truth": row['ground_truth']
                })
                
                # 성공 시 재시도 루프 종료
                break
                
            except Exception as e:
                logger.warning(f"질문 처리 중 오류 발생 (시도 {attempt + 1}/{MAX_RETRIES}): {e}")
                
                if attempt == MAX_RETRIES - 1:
                    logger.error(f"질문 '{question}' 처리 실패 - 최대 재시도 횟수 초과")
                    # 실패한 경우에도 기본 결과 추가
                    batch_results.append({
                        "question": question,
                        "answer": "처리 실패",
                        "contexts": [],
                        "ground_truth": row['ground_truth']
                    })
                else:
                    # 지수 백오프 적용
                    wait_time = RETRY_DELAY * (2 ** attempt)
                    logger.debug(f"{wait_time}초 대기 후 재시도...")
                    time.sleep(wait_time)
    
    return batch_results


if __name__ == "__main__":
    main()
