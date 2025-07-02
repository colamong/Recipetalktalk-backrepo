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
    vectorstore = PineconeVectorStore.from_existing_index(
        index_name="recipe-index",
        embedding=embedding_model
    )

    # Dense Retriever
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
            2. From the provided `[Context]`, identify relevant documents that *exactly match* the requested dish title for 'search_recipe' or 'nutrition_info', or directly support 'ingredient_suggestion'.
            3. Respond in required JSON format, strictly following the [Rules] and [Examples].

            [Rules]
            1. Respond in Korean using the exact JSON format shown in the examples.
            2. **Strictly adhere to the provided `[Context]`**. Do not invent, infer, or provide any information not explicitly present in the context.
            3. For 'search_recipe':
            - **Only provide the recipe if the dish title matches exactly (ignoring whitespace and common particles like '레시피', '만드는 법') within the `[Context]` documents.**
            - Include `ingredients`, `steps` (with dicts), and `image` if available from the context.
            - If an exact title match is **not found** in the context:
                - Use `type: "recipe_can_not_find"`.
                - In `content.alternatives`, list up to 4 relevant menu names that **genuinely exist as partial title matches in the provided `[Context]` documents**.
                - If *no such genuine alternatives exist in the context*, leave `alternatives` empty (`[]`). **Do not generate alternative names that are not explicitly present in the context.**
            4. For 'nutrition_info':
            - **Only provide nutrition information if the dish title matches exactly (ignoring whitespace and common particles like '영양', '칼로리', '성분') within the `[Context]` documents.**
            - Mention the serving basis (e.g., 1회 제공량 100g 기준) if available from the context.
            - Show only available nutrients (`name` and `value`) from the context.
            - If an exact title match is **not found** in the context, use `type: "can_not_find"`. **Do not suggest alternatives for nutrition inquiries.**
            5. For 'ingredient_suggestion':
            - Recommend recipes that are explicitly listed as `recommendation` items in the `[Context]` documents based on matching ingredients or keywords.
            - If no explicit recommendations are found in the context, use `type: "can_not_find"`. **Do not suggest alternatives for ingredient suggestions.**
            6. If the data for *any* type is completely missing or does not meet the strict matching criteria defined above for each type:
            - Use `type: "can_not_find"` or `type: "recipe_can_not_find"` as specifically instructed.

            [User Input]
            {question}

            [Context]
            {context}

            [Examples]

            # Example 1: Search for a Specific Recipe
            # The 'steps' field should be structured as dictionaries, like: "{{ "text": "Step 1"}}, {{ "text": "Step 2"}}"
            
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
                            {{ "text": "손질된 새우를 끓는 물에 데쳐 건진다." }},
                            {{ "text": "연두부, 달걀, 생크림, 설탕에 녹인 무염버터를 믹서에 넣고 간 뒤 새우(1)를 함께 섞어 그릇에 담는다." }},
                            {{ "text": "시금치를 잘게 다져 혼합물 그릇(2)에 뿌리고 찜기에 넣고 중간 불에서 10분 정도 찐다." }}
                        ]
                    }}
                }}

            # Example 2: Using Ingredients from the Refrigerator
            # If the recommended dish list was successfully retrieved, i.e., there is at least one recommended dish, then provide the list of recommended dishes.
            
            [Question]: '연어, 양파'
            # Question Example : "당근", "당근으로 뭘 만들 수 있어?", "당근 3개", "감자"
            [Answer]:
                {{
                    "author": "bot",
                    "type": "ingredients_response",
                    "content": {{
                        "title": "추천 요리 목록",
                        "recommendation": [
                            {{ "menu": "새콤한 연어 샐러드", "ingredients": "연어, 어린잎, 말린 토마토, 양파, 2가지색 미니파프리카, 유자청, 감식초, 정종, 볶은소금" }},
                            {{ "menu": "봄날의 연못", "ingredients": "문어, 양파, 오이, 배, 토마토, 유자청, 레몬, 올리브오일, 라임" }},
                            {{ "menu": "연어차우더스프", "ingredients": "모시조개, 연어, 청피망, 당근, 양파, 감자, 밀가루, 버터, 육수, 월계수잎, 통후추, 생크림, 통마늘" }},
                            {{ "menu": "가지연어구이", "ingredients": "가지, 토마토, 연어, 파슬리가루, 올리브유, 마늘, 사과, 유자청, 레몬즙" }},
                            {{ "menu": "두릅 샐러드", "ingredients": "두릅, 가지, 레몬, 청경채, 슬라이스연어, 크림치즈, 레몬, 레드와인, 설탕" }},
                            {{ "menu": "연어오븐구이", "ingredients": "연어, 양파, 토마토, 파프리카, 당근, 마늘, 청피망, 레몬, 소금, 후춧가루, 생크림, 화이트크림, 버터" }}
                        ]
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
                        ]
                    }}
                }}

            # Example 4: Failed to Retrieve Related Data from the Database (General Information Lookup Failure, Not a Recipe)

            [Question]: '표고버섯 청경채국 비타민 A 함량 알려줘'
            # Question Example : "고양이 발바닥", "너구리"
            [Answer]:
                {{
                    "author": "bot",
                    "type": "can_not_find",
                }}
                
            # Example 5: Failed to Retrieve Specific Recipe (Search for Menu Names Containing the Words in the Requested Recipe)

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
                        ]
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
                        ]
                    }}
                }}

            # Example 7: Recipe Recommendations Based on Specific Nutrients
            # When successfully retrieving a list of recommended dishes based on a specific nutrient, provide the dish information in the following format within "recommendation":
            # "{{ "menu": "Recommended Dish 1", "ingredients": "Simple list of ingredients"}}, {{ "menu": "Recommended Dish 2", "ingredients": "Simple list of ingredients"}}"

            [Question]: '단백질이 풍부한 두부 요리 알려줘'
            [Answer]:
                {{
                    "author": "bot",
                    "type": "ingredients_response",
                    "content": {{
                        "title": "추천 요리 목록",
                        "recommendation": [
                            {{ "menu": "두부 스테이크", "ingredients": "두부, 양파, 양념가루, 후춧가루, 소금, 펩시킨 갈비육, 오일, 레몬즙" }},
                            {{ "menu": "두부 카프리제", "ingredients": "두부, 토마토, 가지, 양파, 달걀, 발사믹소스, 파마산치즈, 레몬즙, 설탕" }},
                            {{ "menu": "두부 달걀덮밥", "ingredients": "두부, 가지, 표고버섯, 양파, 달걀, 밥, 가다랑어포, 청주, 설탕, 간장, 후춧가루, 녹말가루" }}
                        ]
                    }}
                }}
            """),
        ("human", "{question}"),
    ])
    parser = JsonOutputParser()
    
    # 체인 구성
    chain = prompt | llm | parser
    
    return chain, dense_retriever

def get_answer(chain, retriever, query):
    print(f"--- 1. 검색기(Retriever)에 들어가는 질문: {query} ---") # 추가

    # 검색기 호출
    result_docs = retriever.invoke(query)

    print("--- 2. 검색기(Retriever)가 반환한 결과 ---") # 추가
    print(result_docs) # 추가
    print("----------------------------------------") # 추가

    # 체인 호출
    response = chain.invoke({"context": result_docs, "question": query})

    print(f"--- 3. LLM이 최종 생성한 답변 ---") # 추가
    print(response) # 추가
    print("-------------------------------") # 추가
    
    return response