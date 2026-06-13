""" 검색된 청크 + 질문 -> DeepSeek에게 보내 답변을 받는다.
'주어진 자료만 근거로 답하라'고 지시해서 LLM이 지어내는 걸(환각) 막는다.
"""

import os
from openai import OpenAI
from dotenv import load_dotenv

from rag import config

load_dotenv()  # .env 파일에서 DEEPSEEK_API_KEY를 환경변수로 읽어온다

# DeepSeek은 OpenAI와 호환 -> base_url만 바꾸면 openai 라이브러리를 그대로 쓴다
client = OpenAI(
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url=config.DEEPSEEK_BASE_URL,
)

# 시스템 프롬프트: LLM의 행동 규칙. RAG의 '근거 기반 답변'이 여기서 결정된다
SYSTEM_PROMPT = (
    "당신은 주어진 자료에 근거해 답하는 도우미입니다. "
    "아래 '참고 자료'에 있는 내용만 사용해 한국어로 답하세요. "
    "자료에 답이 없으면 '자료에서 찾을 수 없습니다'라고 솔직히 말하세요. 추측하지 마세요."
)


def build_prompt(question, retrieved):
    """검색된 청크들에 번호를 붙여 하나의 '참고 자료' 블록으로 합친다."""
    context = "\n\n".join(
        f"[자료 {i + 1}]\n{chunk}" for i, (_, chunk) in enumerate(retrieved)
    )
    return f"참고 자료:\n{context}\n\n질문: {question}"


def generate(question, retrieved):
    """질문 + 검색 결과를 DeepSeek에 보내 답변 문자열을 받는다."""
    user_msg = build_prompt(question, retrieved)

    # DeepSeek에 실제로 전달되는 메시지 묶음 (system 규칙 + user 자료/질문)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]

    # --- [디버그] LLM에 전달되는 최종 프롬프트 확인용 ---
    print("\n" + "=" * 70)
    print("📤 DeepSeek에 전달되는 프롬프트")
    print("=" * 70)
    for m in messages:
        print(f"\n[{m['role']}]\n{m['content']}")
    print("=" * 70)
    # ------------------------------------------------

    response = client.chat.completions.create(
        model=config.DEEPSEEK_MODEL,
        messages=messages,
        temperature=0.3,   # 낮을수록 자료에 충실 / 높을수록 자유롭게 (RAG는 낮게)
    )
    return response.choices[0].message.content
