import os
import certifi
from langchain_upstage import ChatUpstage
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_core.documents import Document
from langchain import hub as prompts
from pinecone import Pinecone
import torch
from dotenv import load_dotenv
import asyncio
from langchain_core.output_parsers import JsonOutputParser 
import httpx
import logging
import json
from typing import List, Dict, Optional
from duckduckgo_search import DDGS

# 로깅 설정
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()

def init_rag_chain():
    """RAG 체인 초기화"""
    
    # SSL 인증서 설정
    os.environ["SSL_CERT_FILE"] = certifi.where()
    os.environ.pop("REQUESTS_CA_BUNDLE", None)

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

    # 검색 파라미터 개선
    dense_retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 5,  # 더 많은 결과 검색
            "fetch_k": 10,  # 초기 검색 결과 수
            "lambda_mult": 0.3,  # 다양성과 관련성의 균형
            "score_threshold": 0.3  # 점수 임계값 추가
        }
    )

    # LLM (Upstage solar-pro)
    llm = ChatUpstage(
        api_key=os.getenv("UPSTAGE_API_KEY"), 
        model_name="solar-pro",
        temperature=0.3,  # 더 일관된 응답을 위해 온도 낮춤
        max_tokens=2048   # 충분한 토큰 수 확보
    )

    prompt = prompts.pull(owner_repo_commit="ssafy-ai", api_key=os.getenv("LANGSMITH_API_KEY"))

    parser = JsonOutputParser()
    
    # 체인 구성
    chain = prompt | llm | parser
    
    return chain, dense_retriever

class ImprovedDuckDuckGoFirecrawlFallback:
    """개선된 DuckDuckGo 검색 + Firecrawl 크롤링 조합"""
    
    def __init__(self, firecrawl_api_key: str):
        self.firecrawl_api_key = firecrawl_api_key
        self.recipe_keywords = [
            '10000recipe', 'haemukja', 'recipe', '레시피', 'cooking', '요리',
            'food', 'allrecipes', 'cookpad', 'kurly', 'cj', '만개의레시피',
            'naver', 'blog', 'tistory'
        ]
    
    def enhance_query(self, query: str) -> str:
        """쿼리 개선 - 레시피 관련 키워드 추가"""
        recipe_terms = ["레시피", "만드는법", "요리법", "조리법"]
        if not any(term in query for term in recipe_terms):
            return f"{query} 레시피 만드는법"
        return query
    
    async def duckduckgo_search(self, query: str) -> List[Dict]:
        """개선된 DuckDuckGo 검색"""
        try:
            enhanced_query = self.enhance_query(query)
            logger.info(f"[INFO] DuckDuckGo 검색: {enhanced_query}")
            
            with DDGS() as ddgs:
                results = list(ddgs.text(
                    enhanced_query,
                    region='kr-ko',
                    safesearch='moderate',
                    max_results=12
                ))
            
            if not results:
                logger.warning("[WARN] DuckDuckGo 검색 결과 없음")
                return []
            
            # 레시피 사이트 우선순위 정렬
            recipe_sites = []
            blog_sites = []
            general_sites = []
            
            for result in results:
                url = result.get('href', '').lower()
                title = result.get('title', '').lower()
                body = result.get('body', '').lower()
                
                # 레시피 관련 키워드 점수 계산
                score = 0
                for keyword in self.recipe_keywords:
                    if keyword in url:
                        score += 3
                    if keyword in title:
                        score += 2
                    if keyword in body:
                        score += 1
                
                result['score'] = score
                
                if any(site in url for site in ['10000recipe', 'haemukja', 'allrecipes']):
                    recipe_sites.append(result)
                elif any(site in url for site in ['blog', 'tistory']):
                    blog_sites.append(result)
                else:
                    general_sites.append(result)
            
            # 점수순 정렬
            recipe_sites.sort(key=lambda x: x['score'], reverse=True)
            blog_sites.sort(key=lambda x: x['score'], reverse=True)
            general_sites.sort(key=lambda x: x['score'], reverse=True)
            
            # 우선순위: 레시피 전문 사이트 > 블로그 > 일반 사이트
            selected_results = (recipe_sites[:3] + blog_sites[:2] + general_sites[:1])[:5]
            
            logger.info(f"[INFO] 선별된 사이트 수: {len(selected_results)}")
            return selected_results
            
        except Exception as e:
            logger.error(f"DuckDuckGo 검색 실패: {e}")
            return []
    
    async def firecrawl_crawl_url_with_retry(self, url: str, max_retries: int = 2) -> str:
        """개선된 Firecrawl 크롤링"""
        headers = {
            'Authorization': f'Bearer {self.firecrawl_api_key}',
            'Content-Type': 'application/json',
        }
        
        data = {
            'url': url,
            'formats': ['markdown'],
            'onlyMainContent': True,
            'includeTags': ['h1', 'h2', 'h3', 'h4', 'p', 'li', 'ol', 'ul', 'div', 'span'],
            'excludeTags': ['nav', 'footer', 'header', 'aside', 'script', 'style', 'ads', 'iframe'],
            'timeout': 20000,
            'waitFor': 3000
        }
        
        for attempt in range(max_retries):
            try:
                if attempt > 0:
                    delay = min(5, 2 ** attempt)
                    logger.info(f"재시도 {attempt+1}/{max_retries} - {delay}초 대기...")
                    await asyncio.sleep(delay)
                
                async with httpx.AsyncClient(timeout=35.0) as client:
                    response = await client.post(
                        'https://api.firecrawl.dev/v1/crawl',
                        headers=headers,
                        json=data
                    )
                    
                    if response.status_code == 429:
                        logger.warning(f"Rate limit: {url}")
                        if attempt < max_retries - 1:
                            await asyncio.sleep(10)
                            continue
                        return ""
                    
                    response.raise_for_status()
                    result = response.json()
                    
                    if 'data' in result and result['data']:
                        content = result['data'][0].get('markdown', '')
                        if content and len(content.strip()) > 50:
                            logger.info(f"[SUCCESS] 크롤링 성공: {url} ({len(content)} chars)")
                            return self.clean_content(content)
                    
                    return ""
                    
            except Exception as e:
                logger.warning(f"크롤링 오류 {url} (시도 {attempt+1}): {e}")
                if attempt == max_retries - 1:
                    return ""
        
        return ""
    
    def clean_content(self, content: str) -> str:
        """컨텐츠 정리 및 최적화"""
        lines = content.split('\n')
        cleaned_lines = []
        
        skip_patterns = ['광고', '구독', '좋아요', '댓글', '공유', '링크']
        recipe_keywords = ['재료', '만드는법', '조리법', '요리', '레시피', '준비', '과정']
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # 광고성 내용 제거
            if any(pattern in line for pattern in skip_patterns):
                continue
            
            # 레시피 관련 내용 우선 보존
            if any(keyword in line for keyword in recipe_keywords) or len(line) > 10:
                cleaned_lines.append(line)
        
        return '\n'.join(cleaned_lines[:100])  # 최대 100줄로 제한
    
    async def search_and_crawl(self, query: str) -> str:
        """통합 검색 및 크롤링"""
        logger.info(f"[INFO] 웹 검색 fallback 시작: {query}")
        
        # 1. DuckDuckGo 검색
        search_results = await self.duckduckgo_search(query)
        if not search_results:
            return ""
        
        # 2. 검색 결과 요약 (웹 검색 출처 명시)
        content_parts = [f"[웹 검색 결과] '{query}' 관련 정보\n\n이 정보는 웹에서 검색한 최신 정보입니다.\n"]
        
        for i, result in enumerate(search_results, 1):
            title = result.get('title', '')
            url = result.get('href', '')
            body = result.get('body', '')
            
            snippet = f"""
## {i}. {title}
**출처**: {url}
**요약**: {body}
"""
            content_parts.append(snippet)
        
        # 3. 상위 3개 사이트 크롤링
        content_parts.append("\n## 📝 상세 레시피 정보 (웹에서 수집)\n")
        
        for i, result in enumerate(search_results[:3], 1):
            url = result.get('href', '')
            logger.info(f"[INFO] 크롤링 시작 {i}/3: {url}")
            
            content = await self.firecrawl_crawl_url_with_retry(url)
            if content:
                content_parts.append(f"""
### 📋 출처 {i}: {result.get('title', 'Unknown')}
**웹사이트**: {url}

{content}

---
""")
            else:
                logger.warning(f"크롤링 실패: {url}")
            
            # Rate limit 방지를 위한 딜레이
            if i < 3:
                await asyncio.sleep(2)
        
        final_content = "\n".join(content_parts)
        
        if len(final_content.strip()) > 20:
            logger.info(f"[SUCCESS] 웹 검색 성공: {len(final_content)} characters")
            formatted_content = content

            return [Document(
                page_content=formatted_content,
                metadata={
                    "source": "10000recipe",
                    "query": query,
                    "type": "recipe_search",
                    "search_type": "만개의레시피"
                }
            )]
        else:
            logger.warning("[WARN] 충분한 웹 컨텐츠를 찾지 못함")
            return ""

async def duckduckgo_firecrawl_fallback(query: str) -> Optional[List[Document]]:
    """웹 검색 fallback 함수"""
    try:
        firecrawl_api_key = os.getenv("FIRECRAWL_API_KEY")
        if not firecrawl_api_key:
            logger.error("FIRECRAWL_API_KEY가 설정되지 않음")
            return None
        
        fallback_client = ImprovedDuckDuckGoFirecrawlFallback(firecrawl_api_key)
        content = await fallback_client.search_and_crawl(query)
        
        if content:
            if isinstance(content, list) and len(content) > 0:
                doc = content[0]
                save_recipe_deduplicated(
                    link=f"firecrawl:{query}",
                    title=query,
                    content=doc.page_content
                )

            return [Document(
                page_content=f"🌐 웹 검색 출처: 인터넷에서 검색한 최신 정보입니다.\n\n{content}", 
                metadata={
                    "source": "web_search_fallback",
                    "query": query,
                    "type": "recipe_search",
                    "search_type": "웹 검색"
                }
            )]
        return None
        
    except Exception as e:
        logger.error(f"웹 검색 fallback 실패: {e}")
        return None
    
import requests
from bs4 import BeautifulSoup


def search_10000recipe(query: str, max_results=1) -> list:
    """
    만개의레시피 사이트에서 검색 결과 링크를 가져옴
    """
    search_url = f"https://www.10000recipe.com/recipe/list.html?q={query}"
    res = requests.get(search_url)
    res.raise_for_status()
    soup = BeautifulSoup(res.text, 'html.parser')
    
    links = []
    for a in soup.select('.common_sp_link')[:max_results]:
        href = a.get('href')
        if href and '/recipe/' in href:
            links.append(f"https://www.10000recipe.com{href}")
    return links


def crawl_10000recipe(recipe_url: str, query: str) -> str:
    response = requests.get(recipe_url)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, 'html.parser')

    # 대표 이미지 추출
    img_tag = soup.select_one('#main_thumbs')
    img_url = img_tag['src'] if img_tag else ''
    if img_url and img_url.startswith('/'):
        img_url = 'https://recipe1.ezmember.co.kr' + img_url

    # 제목
    title = query.strip()

    # 재료
    ingredients = []
    for li in soup.select('.ready_ingre3 ul li'):
        for tag in li.find_all(['a', 'button']):
            tag.decompose()
        text = li.get_text(strip=True)
        if text and '구매' not in text:
            ingredients.append(text)

    # 순서
    steps = [s.get_text(strip=True) for s in soup.select('.view_step_cont')]

    # 메뉴명 명시적으로 추가
    content = f"메뉴명: {query}\n이미지: {img_url}\n# {title}\n\n## 재료\n"
    content += "\n".join(f"- {i}" for i in ingredients)
    content += "\n\n## 만드는 법\n" + "\n".join(f"{idx+1}. {s}" for idx, s in enumerate(steps))

    return content



def validate_and_parse_response(response) -> dict:
    """응답 검증 및 파싱"""
    try:
        if isinstance(response, str):
            response_dict = json.loads(response)
        elif isinstance(response, dict):
            response_dict = response
        else:
            raise ValueError("Invalid response type")
        
        # 필수 필드 검증
        required_fields = ['author', 'type', 'content']
        for field in required_fields:
            if field not in response_dict:
                raise ValueError(f"Missing required field: {field}")
        
        return response_dict
        
    except Exception as e:
        logger.error(f"응답 파싱 실패: {e}")
        return {
            "author": "bot",
            "type": "error",
            "content": {
                "title": "응답 처리 오류",
                "text": "죄송합니다. 응답을 처리하는 중 오류가 발생했습니다.",
                "actions": ["처음으로"]
            }
        }

async def get_answer(chain, dense_retriever, query: str) -> dict:
    """개선된 RAG 답변 생성 함수"""
    
    logger.info(f"=== 질문 처리 시작: {query} ===")
    
    # 1. 기본 벡터 검색
    try:
        logger.info("--- 1. 벡터 검색 시작 ---")
        result_docs = dense_retriever.invoke(query)
        logger.info(f"검색된 문서 수: {len(result_docs)}")
        
        if result_docs:
            for i, doc in enumerate(result_docs):
                logger.info(f"문서 {i+1}: {doc.page_content[:100]}...")
        
    except Exception as e:
        logger.error(f"벡터 검색 실패: {e}")
        result_docs = []
    
    # 2. LLM 1차 응답 생성
    try:
        logger.info("--- 2. LLM 1차 응답 생성 ---")
        
        if hasattr(chain, "ainvoke"):
            response = await chain.ainvoke({"context": result_docs, "question": query})
        else:
            response = chain.invoke({"context": result_docs, "question": query})
        
        response_dict = validate_and_parse_response(response)
        logger.info(f"1차 응답 타입: {response_dict.get('type')}")
        
        # 성공적인 응답이면 바로 반환
        if response_dict.get('type') not in ['can_not_find', 'recipe_can_not_find', 'error']:
            logger.info("[SUCCESS] 벡터 검색으로 답변 완료")
            if 'content' in response_dict and isinstance(response_dict['content'], dict):
                response_dict['content']['search_type'] = '벡터DB'
            return response_dict
            
    except Exception as e:
        logger.error(f"LLM 1차 응답 생성 실패: {e}")
        response_dict = {"type": "can_not_find"}
    
    # 3. 웹 검색 fallback
    logger.info("--- 3. 웹 검색 fallback 시작 ---")
    
    try:
        fallback_docs = await recipe_web_fallback(query)
        
        if fallback_docs:
            logger.info("🌐 웹 검색 성공 - LLM 재실행")
            
            # 기존 문서와 웹 검색 결과 결합
            combined_docs = result_docs + fallback_docs
            
            if hasattr(chain, "ainvoke"):
                fallback_response = await chain.ainvoke({
                    "context": combined_docs, 
                    "question": query
                })
            else:
                fallback_response = chain.invoke({
                    "context": combined_docs, 
                    "question": query
                })
            
            fallback_dict = validate_and_parse_response(fallback_response)
            logger.info(f"웹 검색 후 응답 타입: {fallback_dict.get('type')}")
            
            # 웹 검색 결과로 성공하면 반환 (웹 검색 출처 표시 추가)
            if fallback_dict.get('type') not in ['can_not_find', 'recipe_can_not_find', 'error']:
                # 응답에 웹 검색 출처 표시 추가
                if 'content' in fallback_dict and 'text' in fallback_dict['content']:
                    original_text = fallback_dict['content']['text']
                
                logger.info("[SUCCESS] 웹 검색으로 답변 완료")
                return fallback_dict
        
    except Exception as e:
        logger.error(f"웹 검색 fallback 실패: {e}")
    
    # 4. 최종 실패 응답
    logger.warning("=== 모든 검색 방법 실패 ===")
    return {
        "author": "bot",
        "type": "can_not_find",
        "content": {
            "title": "레시피를 찾을 수 없습니다",
            "text": f"죄송합니다. '{query}'에 대한 레시피를 찾을 수 없습니다. 다른 요리명으로 검색해보시겠어요?",
            "actions": ["처음으로", "레시피 찾아보기"]
        }
    }

async def recipe_web_fallback(query: str) -> Optional[List[Document]]:
    """
    만개의레시피 먼저 시도 → 실패 시 DuckDuckGo + Firecrawl
    포맷은 기존 Firecrawl 포맷에 맞춤
    """
    try:
        logger.info(f"[INFO] 만개의레시피 우선 검색 시작: {query}")

        # 1️⃣ 만개의레시피 사이트 검색
        recipe_links = search_10000recipe(query)
        logger.info(f"[INFO] 만개의레시피 검색 결과: {recipe_links}")
        
        if recipe_links:
            content = crawl_10000recipe(recipe_links[0],query)
            if len(content.strip()) > 50:
                logger.info("[SUCCESS] 만개의레시피 크롤링 성공")

                if recipe_links:
                    save_recipe_deduplicated(
                        link=recipe_links[0],
                        title=query,
                        content=content
                    )

                # ✅ 포맷팅 없이, 순수 크롤링 내용만 사용
                formatted_content = content

                return [Document(
                    page_content=formatted_content,
                    metadata={
                        "source": "10000recipe",
                        "query": query,
                        "type": "recipe_search",
                        "search_type": "만개의레시피"
                    }
                )]

        # 2️⃣ 실패 시 DuckDuckGo + Firecrawl fallback
        logger.info("[INFO] 만개의레시피 실패 - DuckDuckGo+Firecrawl fallback 실행")
        return await duckduckgo_firecrawl_fallback(query)

    except Exception as e:
        logger.error(f"레시피 fallback 전체 실패: {e}")
        return None
    
def add_web_search_notice(answer_dict):
    # 벡터DB 검색이 아닌 경우에만 안내문 추가
    if answer_dict.get('type') != 'recipe_response':
        return answer_dict

    content = answer_dict.get('content', {})
    
    search_type = content.get('search_type', '')
    if search_type not in ['벡터DB', 'vector_db']:
        notice = "🌐 [웹검색] "
        content['title'] = notice + content.get('title', '')

    # actions가 없으면 새로 생성
    if 'actions' not in content or not isinstance(content['actions'], list):
        content['actions'] = []

    # 처음으로 버튼 추가
    if "처음으로" not in content['actions']:
        content['actions'].append("처음으로")

    answer_dict['content'] = content
    return answer_dict

def add_nutrition_action(answer_dict):
    content = answer_dict.get('content', {})
    title = content.get('title', '').strip()

    # nutrition_response면 영양정보 버튼은 추가 안 하고 "처음으로"만 추가
    if answer_dict.get('type') == 'nutrition_response':
        if 'actions' not in content or not isinstance(content['actions'], list):
            content['actions'] = []
        if "처음으로" not in content['actions']:
            content['actions'].append("처음으로")
        answer_dict['content'] = content
        return answer_dict

    search_type = content.get('search_type', '')
    if search_type in ['벡터DB', 'vector_db']:
        if 'actions' not in content or not isinstance(content['actions'], list):
            content['actions'] = []

        # 영양정보 버튼 추가
        action_label = f"{title}\n 영양정보 확인하기" if title else "영양정보 확인하기"
        if action_label not in content['actions']:
            content['actions'].append(action_label)

        # 처음으로 버튼 추가
        if "처음으로" not in content['actions']:
            content['actions'].append("처음으로")

        answer_dict['content'] = content
    return answer_dict

import json
import os

RECIPE_SAVE_DIR = "recipes"
META_FILE = os.path.join(RECIPE_SAVE_DIR, "metadata.json")

def load_metadata():
    if not os.path.exists(META_FILE):
        return {}
    with open(META_FILE, "r", encoding="utf-8") as f:
        return json.load(f)

def save_metadata(metadata):
    with open(META_FILE, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

def save_recipe_deduplicated(link: str, title: str, content: str):
    os.makedirs(RECIPE_SAVE_DIR, exist_ok=True)
    metadata = load_metadata()

    if link in metadata:
        # 이미 저장 → 카운트만 +1
        metadata[link]["count"] += 1
        save_metadata(metadata)
        logger.info(f"[INFO] 이미 존재하는 링크 → 카운트 증가: {link}")
        return

    # 새 레시피 저장
    safe_title = title.replace(" ", "_")
    filename = f"{safe_title}.md"
    filepath = os.path.join(RECIPE_SAVE_DIR, filename)

    with open(filepath, "w", encoding="utf-8") as f:
        f.write(content)

    metadata[link] = {
        "filename": filename,
        "count": 1
    }
    save_metadata(metadata)
    logger.info(f"[INFO] 새 레시피 저장 완료: {filename}")
