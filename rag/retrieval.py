""" 질문 -> 벡터화 -> 모든 청크와 유사도 비교 -> 가장 비슷한 K개 반환
'의미가 비슷하다 = 두 벡터가 이루는 각도가 작다'를 직접 계산하는 부분
"""

import json
import numpy as np
from sentence_transformers import SentenceTransformer

from rag import config

# 모델과 색인은 매번 불러오면 느리므로, 한 번만 로드해서 재사용한다
_model = None
_chunks = None
_embeddings = None


def _load():
    # 처음 호출될 때 한 번만 모델/청크/벡터를 메모리에 올린다.
    global _model, _chunks, _embeddings
    if _model is None:
        _model = SentenceTransformer(config.EMBED_MODEL)
        with open(config.CHUNKS_PATH, encoding="utf-8") as f:
            _chunks = json.load(f)
        _embeddings = np.load(config.EMBEDDINGS_PATH)


def cosine_similarity(query_vec, matrix):
    """질문 벡터 1개 vs 청크 벡터 여러 개의 코사인 유사도를 한 번에 계산.
    각 벡터를 길이 1로 정규화하면 내적(@)이 곧 코사인 유사도가 된다 (1에 가까울수록 비슷)."""
    q = query_vec / np.linalg.norm(query_vec)                   # 질문 벡터 정규화
    m = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)  # 청크 벡터들 정규화
    return m @ q          # 결과: (청크 수,) 모양의 유사도 점수 배열


def retrieve(question, top_k=config.TOP_K):
    """
    1. 질문 벡터화
    2. 모든 청크와 코사인 유사도 계산
    3. 내림차순 정렬 후 상위 K개만 반환
    """
    _load()
    q_vec = _model.encode(question)                  # 질문도 '같은 모델'로 벡터화 (중요!)
    scores = cosine_similarity(q_vec, _embeddings)
    top_idx = np.argsort(scores)[::-1][:top_k]       # 점수 높은 순 정렬 -> 상위 K개 인덱스
    return [(float(scores[i]), _chunks[i]) for i in top_idx]


if __name__ == "__main__":
    # 이 파일만 단독 실행하면 '검색'만 따로 테스트할 수 있다
    # 실행: python -m rag.retrieval
    for score, chunk in retrieve("What is Naive RAG?"):
        print(f"\n[유사도 {score:.3f}]\n{chunk[:200]}...")
