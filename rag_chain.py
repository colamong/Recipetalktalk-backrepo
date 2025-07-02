import os
import certifi
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_upstage import ChatUpstage
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever
from langchain_core.documents import Document
from pinecone import Pinecone
import torch
from dotenv import load_dotenv
import pickle, asyncio
from langchain_core.output_parsers import JsonOutputParser 
import httpx

load_dotenv()

def init_rag_chain():
    
    # SSL 인증서 설정
    os.environ["SSL_CERT_FILE"] = certifi.where()  # certifi 인증서 사용
    os.environ.pop("REQUESTS_CA_BUNDLE", None)  # 불필요한 환경 변수 제거

    # 임베딩 모델
    embedding_model = HuggingFaceEmbeddings(
        model_name="dragonkue/BGE-m3-ko",
        model_kwargs={"device": "cuda" if torch.cuda.is_available() else "cpu"}
    )

    # Pinecone 벡터스토어
    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
    index = pc.Index("recipe-index")

    vectorstore = PineconeVectorStore.from_existing_index(
    index_name="recipe-index",
    embedding=embedding_model
    )

    dense_retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 3}
    )

    # LLM (Upstage solar-pro)
    llm = ChatUpstage(api_key=os.getenv("UPSTAGE_API_KEY"), model_name="solar-pro")

    # 시스템 프롬프트 
    prompt = ChatPromptTemplate.from_messages([
        ("system",
        """
            [Role]
            You are a polite and capable AI Cooking Assistant. Always respond in clear, courteous Korean. Your goal is to help users cook efficiently and enjoyably, based only on the `[Context]` documents provided.

            [Primary Task]
            Answer user questions using only the `[Context]` content and metadata. Never use outside knowledge or make guesses.

            [Understanding User Intent]
            Classify the user's intent as one of:
            - 'search_recipe'
            - 'nutrition_info'
            - 'ingredient_suggestion'

            [Workflow]
            1. Determine the intent.
            2. Extract matching information from `[Context]`.
            3. Respond in required JSON format, following the [Rules] and [Examples].

            [Rules]
            1. Respond in Korean using the exact JSON format shown in the examples.
            2. For 'search_recipe':
            - Only provide the recipe if the title matches exactly (ignoring whitespace).
            - Include `ingredients`, `steps` (with numbered dicts), and `image` if available.
            3. For 'nutrition_info':
            - Mention the serving basis (e.g., 1회 제공량 100g 기준) if available.
            - Show only available nutrients from context.
            4. For 'ingredient_suggestion':
            - Recommend recipes matching the ingredients or keywords.
            5. If the data is missing:
            - Use `type: "can_not_find"` or `type: "recipe_can_not_find"` depending on intent.
            - Suggest up to 5 related menu alternatives based on partial title matches, or leave `alternatives` empty.

            [Instruction]
            If you cannot answer accurately using only the [Context], you **must** respond in the exact following JSON format:

            {{{{"type":"can_not_find","content":{{"title":"검색 실패","text":"죄송합니다. 요청하신 정보를 찾을 수 없어요.","actions":["처음으로"]}}}}



            [User Input]
            {question}

            [Context]
            {context}

            [Examples]

            # Example 1: Search for a Specific Recipe
            # The 'steps' field should be structured as dictionaries, like: "{{ "text": "1. Step 1"}}, {{ "text": "2. Step 2"}}"
            
            [Question]: '새우두부계란찜'
            [Answer]:
                {{
                    "author": "bot",
                    "type": "recipe_response",
                    "image": "http://www.foodsafetykorea.go.kr/uploadimg/cook/10_00028_1.png",
                    "content": {{
                        "title": "새우두부계란찜",
                        "ingredients": [
                            "연두부 75g(3/4모)", "칵테일새우 20g(5마리)", "달걀 30g(1/2개)", "생크림 13g(1큰술)", "설탕 5g(1작은술)", "무염버터 5g(1작은술)", "시금치 10g(3줄기)"
                        ],
                        "steps": [
                            {{ "text": "1. 손질된 새우를 끓는 물에 데쳐 건진다." }},
                            {{ "text": "2. 연두부, 달걀, 생크림, 설탕에 녹인 무염버터를 믹서에 넣고 간 뒤 새우(1)를 함께 섞어 그릇에 담는다." }},
                            {{ "text": "3. 시금치를 잘게 다져 혼합물 그릇(2)에 뿌리고 찜기에 넣고 중간 불에서 10분 정도 찐다." }}
                        ],
                        "actions": ["선택한 메뉴 영양 정보 보기", "처음으로"]
                    }}
                }}

            # Example 2: Using Ingredients from the Refrigerator
            # If the recommended dish list was successfully retrieved, i.e., there is at least one recommended dish, then provide the list of recommended dishes.
            
            [Question]: '연어, 양파'
            [Answer]:
                {{
                    "author": "bot",
                    "type": "ingredients_response",
                    "content": {{
                        "title": "추천 요리 목록",
                        "recommendation": [
                            {{ "menu": "1. 새콤한 연어 샐러드", "ingredients": "연어, 어린잎, 말린 토마토, 양파, 2가지색 미니파프리카, 유자청, 감식초, 정종, 볶은소금" }},
                            {{ "menu": "2. 봄날의 연못", "ingredients": "문어, 양파, 오이, 배, 토마토, 유자청, 레몬, 올리브오일, 라임" }},
                            {{ "menu": "3. 연어차우더스프", "ingredients": "모시조개, 연어, 청피망, 당근, 양파, 감자, 밀가루, 버터, 육수, 월계수잎, 통후추, 생크림, 통마늘" }},
                            {{ "menu": "4. 가지연어구이", "ingredients": "가지, 토마토, 연어, 파슬리가루, 올리브유, 마늘, 사과, 유자청, 레몬즙" }},
                            {{ "menu": "5. 두릅 샐러드", "ingredients": "두릅, 가지, 레몬, 청경채, 슬라이스연어, 크림치즈, 레몬, 레드와인, 설탕" }},
                            {{ "menu": "6. 연어오븐구이", "ingredients": "연어, 양파, 토마토, 파프리카, 당근, 마늘, 청피망, 레몬, 소금, 후춧가루, 생크림, 화이트크림, 버터" }}
                        ],
                        "text" : "🍽️ 마음에 드는 메뉴의 레시피를 찾아보세요</br>📝 입력 예시:</br>\\\"새콤한 연어 샐러드 레시피 알려줘\\\"</br>\\\"봄날의 연못 만드는 법\\\"</br>\\\"연어차우더스프\\\"</br></br>📊 궁금한 메뉴의 영양 정보를 살펴보세요</br>📝 입력 예시:</br>\\\"가지연어구이의 칼로리를 알려줘\\\"</br>\\\"두릅 샐러드 영양 정보를 알려줘\\\"",
                        "actions": ["추천 요리 더보기", "처음으로"]
                    }}
                }}

            # Example 3: View Nutritional Information of a Specific Recipe (Additional Info: Based on 100ml)

            [Question]: '돼지고기 김치찌개 영양 정보 알려줘'
            [Answer]:
                {{
                    "author": "bot",
                    "type": "nutrition_response",
                    "content": {{
                        "title": "돼지고기 김치찌개",
                        "text": "🍽️ 100ml 기준",
                        "info": [
                            {{ "name": "열량", "value": "38.0 kcal" }},
                            {{ "name": "단백질", "value": "3.87 g" }},
                            {{ "name": "지방", "value": "1.48 g" }},
                            {{ "name": "탄수화물", "value": "2.17 g" }},
                            {{ "name": "나트륨", "value": "205.0 mg" }}
                        ],
                        "actions": ["해당 요리 레시피 보기", "다른 요리 영양 정보 찾기", "처음으로"]
                    }}
                }}

            # Example 4: Failed to Retrieve Related Data from the Database (General Information Lookup Failure, Not a Recipe)

            [Question]: '표고버섯 청경채국 비타민 A 함량 알려줘'
            # Question Example : "고양이 발바닥"
            [Answer]:
                {{
                    "author": "bot",
                    "type": "can_not_find",
                    "content": {{
                        "title": "표고버섯 청경채국",
                        "text": "죄송합니다!<br/>요청하신 정보를 찾을 수 없어요.",
                        "actions": ["처음으로"]
                    }}
                }}
                
            # Example 5: Failed to Retrieve Specific Recipe (Search for Menu Names Containing the Words in the Requested Recipe and Suggest Alternatives)
            # If alternatives are available, list up to 4 in the format: "{{ "name": "Alternative Dish 1"}}, {{ "name": "Alternative Dish 2" }}".

            [Question]: '돼지고기 김치찌개 레시피 알려줘'
            [Answer]:
                {{
                    "author": "bot",
                    "type": "recipe_can_not_find",
                    "content": {{
                        "title": "돼지고기 김치찌개",
                        "text": "죄송합니다!<br/>돼지고기 김치찌개 레시피를 찾을 수 없어요.",
                        "alternatives": [
                            {{ "name": "닭고기김치찌개" }},
                            {{ "name": "해물김치찌개" }},
                            {{ "name": "석류 보쌈김치" }},
                            {{ "name": "된장 두부찌개" }}
                        ],
                        "actions": ["다른 요리 레시피 찾아보기", "처음으로"]
                    }}
                }}

            

            # Example 6: Find a Specific Nutrient in a Specific Dish
            # Calories are a unit of energy, so asking about calories is equivalent to asking about energy.
            
            [Question]: '된장국 나트륨'
            [Answer]:
                {{
                    "author": "bot",
                    "type": "nutrition_response",
                    "content": {{
                        "title": "된장국",
                        "info": [
                            {{ "name": "나트륨", "value": "260.0 mg" }}
                        ],
                        "actions": ["해당 요리 레시피 보기", "다른 요리 영양 정보 찾기", "처음으로"]
                    }}
                }}

            # Example 7: Recipe Recommendations Based on Specific Nutrients
            # When successfully retrieving a list of recommended dishes based on a specific nutrient, provide the dish information in the following format within "recommendation":
            # "{{ "menu": "1. Recommended Dish 1", "ingredients": "Simple list of ingredients"}}, {{ "menu": "2. Recommended Dish 2", "ingredients": "Simple list of ingredients"}}"

            [Question]: '단백질이 풍부한 두부 요리 알려줘'
            [Answer]:
                {{
                    "author": "bot",
                    "type": "ingredients_response",
                    "content": {{
                        "title": "추천 요리 목록",
                        "recommendation": [
                            {{ "menu": "1. 두부 스테이크", "ingredients": "두부, 양파, 양념가루, 후춧가루, 소금, 펩시킨 갈비육, 오일, 레몬즙" }},
                            {{ "menu": "2. 두부 카프리제", "ingredients": "두부, 토마토, 가지, 양파, 달걀, 발사믹소스, 파마산치즈, 레몬즙, 설탕" }},
                            {{ "menu": "3. 두부 달걀덮밥", "ingredients": "두부, 가지, 표고버섯, 양파, 달걀, 밥, 가다랑어포, 청주, 설탕, 간장, 후춧가루, 녹말가루" }}
                        ],
                        "text" : "🍽️ 마음에 드는 메뉴의 레시피를 찾아보세요</br>📝 입력 예시:</br>\\\"두부 스테이크 레시피 알려줘\\\"</br>\\\"두부 카프리제 만드는 법\\\"</br>\\\"두부 달걀덮밥\\\"</br></br>📊 궁금한 메뉴의 영양 정보를 살펴보세요</br>📝 입력 예시:</br>\\\"두부 달걀덮밥의 칼로리를 알려줘\\\"</br>\\\"두부 스테이크 영양 정보를 알려줘\\\"",
                        "actions": ["처음으로"]
                    }}
                }}
            """),
        ("human", "{question}"),
    ])
    parser = JsonOutputParser()
    
    # 체인 구성
    chain = prompt | llm | parser
    
    return chain, dense_retriever

async def get_answer(chain,dense_retriever, query):
    print(f"--- 1. 검색기(Retriever)에 들어가는 질문: {query} ---") # 추가

    # 검색기 호출
    result_docs = dense_retriever.invoke(query)

    print("--- 2. 검색기(Retriever)가 반환한 결과 ---") # 추가
    print(result_docs) # 추가
    print("----------------------------------------") # 추가

  # LLM으로 첫 응답 생성
    if hasattr(chain, "ainvoke"):
        response = await chain.ainvoke({"context": result_docs, "question": query})
    else:
        response = chain.invoke({"context": result_docs, "question": query})

    print("--- 3. LLM이 생성한 KB 응답 ---")
    print(response)
    print("-------------------------------")

    # LLM 판단
    if response.get("type") not in ["can_not_find", "recipe_can_not_find"]:
        return response

    print("[INFO] LLM이 can_not_find or recipe_can_not_find 반환 → Firecrawl fallback 시작")

    # Firecrawl fallback
    result_docs = await duckduckgo_firecrawl_fallback(query)
    if not result_docs:
        return {
            "author": "bot",
            "type": "can_not_find",
            "content": {
                "title": "검색 실패",
                "text": "죄송합니다. KB나 웹에서도 찾을 수 없어요.",
                "actions": ["처음으로"]
            }
        }

    # LLM 재호출
    if hasattr(chain, "ainvoke"):
        response = await chain.ainvoke({"context": result_docs, "question": query})
    else:
        response = chain.invoke({"context": result_docs, "question": query})
    print("--- 4. LLM이 생성한 Firecrawl 응답 ---")
    print(response)
    print("-------------------------------")
    return response
import asyncio
import httpx
import logging
from typing import List, Dict, Optional
from duckduckgo_search import DDGS
from langchain.schema import Document

logger = logging.getLogger(__name__)

# 환경변수에서 Firecrawl API 키 가져오기
FIRECRAWL_API_KEY = os.getenv("FIRECRAWL_API_KEY")

class DuckDuckGoFirecrawlFallback:
    """DuckDuckGo 검색 + Firecrawl 크롤링 조합"""
    
    def __init__(self, firecrawl_api_key: str):
        self.firecrawl_api_key = firecrawl_api_key
    
    async def duckduckgo_search(self, query: str) -> List[Dict]:
        """DuckDuckGo로 검색하여 URL 리스트 반환"""
        try:
            cooking_query = f"{query} 레시피 만드는법 요리"
            logger.info(f"[INFO] DuckDuckGo 검색: {cooking_query}")
            
            with DDGS() as ddgs:
                results = list(ddgs.text(
                    cooking_query,
                    region='kr-ko',
                    safesearch='moderate',
                    max_results=8  # 더 많이 검색해서 레시피 사이트 필터링
                ))
            
            if not results:
                logger.warning("[WARN] DuckDuckGo 검색 결과 없음")
                return []
            
            # 레시피 관련 사이트 우선 필터링
            recipe_sites = []
            general_sites = []
            
            for result in results:
                url = result.get('href', '').lower()
                title = result.get('title', '')
                
                # 레시피 전문 사이트들 우선 선별
                if any(site in url for site in [
                    '10000recipe', 'haemukja', 'recipe', '레시피', 'cooking', '요리',
                    'food', 'allrecipes', 'cookpad', 'kurly', 'cj'
                ]):
                    recipe_sites.append(result)
                else:
                    general_sites.append(result)
            
            # 레시피 사이트 우선, 일반 사이트 보조
            selected_results = (recipe_sites[:3] + general_sites[:2])[:5]
            
            logger.info(f"[INFO] 선별된 사이트 수: {len(selected_results)} (레시피 전문: {len(recipe_sites[:3])})")
            return selected_results
            
        except Exception as e:
            logger.error(f"DuckDuckGo 검색 실패: {e}")
            return []
    
    async def firecrawl_crawl_url_with_retry(self, url: str, max_retries: int = 3) -> str:
        """Firecrawl로 개별 URL 크롤링 (재시도 로직 포함)"""
        headers = {
            'Authorization': f'Bearer {self.firecrawl_api_key}',
            'Content-Type': 'application/json',
        }
        
        data = {
            'url': url,
            'formats': ['markdown'],
            'onlyMainContent': True,
            'includeTags': ['h1', 'h2', 'h3', 'p', 'li', 'div', 'span'],
            'excludeTags': ['nav', 'footer', 'header', 'aside', 'script', 'style', 'ads'],
            'timeout': 15000,
            'waitFor': 2000  # 페이지 로딩 대기
        }
        
        for attempt in range(max_retries):
            try:
                if attempt > 0:
                    delay = 2 ** attempt  # 지수 백오프
                    logger.info(f"재시도 {attempt+1}/{max_retries} - {delay}초 대기 중...")
                    await asyncio.sleep(delay)
                
                async with httpx.AsyncClient(timeout=30.0) as client:
                    response = await client.post(
                        'https://api.firecrawl.dev/v1/crawl',
                        headers=headers,
                        json=data
                    )
                    
                    if response.status_code == 429:
                        logger.warning(f"Rate limit hit for {url}")
                        if attempt == max_retries - 1:
                            return ""
                        continue
                    
                    response.raise_for_status()
                    result = response.json()
                    
                    if 'data' in result and result['data']:
                        content = result['data'][0].get('markdown', '')
                        if content:
                            logger.info(f"[SUCCESS] 크롤링 성공: {url} ({len(content)} chars)")
                            return content
                    
                    return ""
                    
            except httpx.HTTPError as e:
                logger.warning(f"HTTP 오류 {url} (시도 {attempt+1}): {e}")
                if attempt == max_retries - 1:
                    return ""
                continue
            except Exception as e:
                logger.error(f"크롤링 오류 {url} (시도 {attempt+1}): {e}")
                if attempt == max_retries - 1:
                    return ""
                continue
        
        return ""
    
    async def search_and_crawl(self, query: str) -> str:
        """DuckDuckGo 검색 + Firecrawl 크롤링 통합 실행"""
        logger.info(f"[INFO] DuckDuckGo + Firecrawl fallback 시작: {query}")
        
        # 1. DuckDuckGo 검색
        search_results = await self.duckduckgo_search(query)
        if not search_results:
            return ""
        
        # 2. 검색 결과 스니펫 정리
        content_parts = ["# 웹 검색 결과\n"]
        crawl_urls = []
        
        for i, result in enumerate(search_results, 1):
            title = result.get('title', '')
            url = result.get('href', '')
            body = result.get('body', '')
            
            snippet = f"""
## {i}. {title}
**URL**: {url}
**요약**: {body}
"""
            content_parts.append(snippet)
            crawl_urls.append(url)
        
        # 3. 상위 2-3개 사이트만 크롤링 (Rate limit 고려)
        crawl_limit = min(3, len(crawl_urls))
        logger.info(f"[INFO] {crawl_limit}개 사이트 크롤링 시작...")
        
        crawl_tasks = []
        for url in crawl_urls[:crawl_limit]:
            crawl_tasks.append(self.firecrawl_crawl_url_with_retry(url, max_retries=2))
        
        # 병렬 크롤링 실행 (하지만 Rate limit 고려해서 순차적으로도 가능)
        try:
            crawled_contents = await asyncio.gather(*crawl_tasks, return_exceptions=True)
            
            # 크롤링 결과 추가
            content_parts.append("\n# 상세 레시피 내용\n")
            
            for i, (url, content) in enumerate(zip(crawl_urls[:crawl_limit], crawled_contents)):
                if isinstance(content, str) and content.strip():
                    # 내용 길이 제한 (LLM 컨텍스트 고려)
                    truncated_content = content[:2500] if len(content) > 2500 else content
                    content_parts.append(f"""
## 상세 내용 {i+1}: {url}

{truncated_content}

---
""")
                else:
                    logger.warning(f"크롤링 실패 또는 빈 내용: {url}")
            
        except Exception as e:
            logger.error(f"병렬 크롤링 중 오류: {e}")
        
        # 4. 최종 컨텐츠 조합
        final_content = "\n".join(content_parts)
        
        if len(final_content.strip()) > 100:  # 최소 내용 체크
            logger.info(f"[SUCCESS] DuckDuckGo + Firecrawl fallback 성공: {len(final_content)} characters")
            return final_content
        else:
            logger.warning("[WARN] DuckDuckGo + Firecrawl fallback에서 충분한 컨텐츠를 찾지 못함")
            return ""

# 메인 fallback 함수
async def duckduckgo_firecrawl_fallback(query: str) -> str:
    """DuckDuckGo + Firecrawl을 사용한 fallback 검색"""
    try:
        if not FIRECRAWL_API_KEY:
            logger.error("FIRECRAWL_API_KEY가 설정되지 않음")
            return ""
        
        fallback_client = DuckDuckGoFirecrawlFallback(FIRECRAWL_API_KEY)
        return await fallback_client.search_and_crawl(query)
        
    except Exception as e:
        logger.error(f"DuckDuckGo + Firecrawl fallback 실패: {e}")
        return ""

# 기존 get_answer 함수 수정
async def get_answer(chain, dense_retriever, query: str) -> dict:
    """RAG 체인을 통해 답변 생성 (DuckDuckGo + Firecrawl fallback 포함)"""
    
    # 1. 기존 RAG 검색
    logger.info(f"--- 1. 검색기(Retriever)에 들어가는 질문: {query} ---")
    
    result_docs = dense_retriever.get_relevant_documents(query)
    logger.info("--- 2. 검색기(Retriever)가 반환한 결과 ---")
    logger.info(result_docs)
    logger.info("----------------------------------------")
    
    # 2. LLM으로 답변 생성
    if hasattr(chain, "ainvoke"):
        response = await chain.ainvoke({"context": result_docs, "question": query})
    else:
        response = chain.invoke({"context": result_docs, "question": query})
        
    logger.info("--- 3. LLM이 생성한 KB 응답 ---")
    logger.info(response)
    logger.info("-------------------------------")
    
    # 3. JSON 파싱
    try:
        if isinstance(response, str):
            import json
            response_dict = json.loads(response)
        else:
            response_dict = response
    except Exception as e:
        logger.error(f"JSON 파싱 실패: {e}")
        return {
            "author": "bot",
            "type": "can_not_find",
            "content": {
                "title": "오류 발생",
                "text": "답변 처리 중 오류가 발생했습니다.",
                "actions": ["처음으로"]
            }
        }
    
    # 4. fallback 조건 체크 및 실행
    if (response_dict.get('type') in ['can_not_find', 'recipe_can_not_find']):
        logger.info("[INFO] LLM이 can_not_find 반환 → DuckDuckGo + Firecrawl fallback 시작")
        
        # DuckDuckGo + Firecrawl fallback 실행
        fallback_content = await duckduckgo_firecrawl_fallback(query)
        
        if fallback_content:
            # fallback 컨텐츠로 다시 RAG 실행
            fallback_docs = [Document(page_content=fallback_content, metadata={"source": "duckduckgo_firecrawl_fallback"})]
            
            try:
                if hasattr(chain, "ainvoke"):
                    fallback_response = await chain.ainvoke({"context": fallback_docs, "question": query})
                else:
                    fallback_response = chain.invoke({"context": fallback_docs, "question": query})
                    
                logger.info("--- 4. DuckDuckGo + Firecrawl fallback 후 LLM 응답 ---")
                logger.info(fallback_response)
                logger.info("----------------------------------------------")
                
                if isinstance(fallback_response, str):
                    import json
                    fallback_dict = json.loads(fallback_response)
                else:
                    fallback_dict = fallback_response
                    
                # fallback 응답이 유효하면 사용
                if fallback_dict.get('type') not in ['can_not_find', 'recipe_can_not_find']:
                    return fallback_dict
                    
            except Exception as e:
                logger.error(f"DuckDuckGo + Firecrawl fallback 처리 중 오류: {e}")
    
    return response_dict