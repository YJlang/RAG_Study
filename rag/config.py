""" 모든 설정값을 한 곳에 모아둔다. (값을 코드 곳곳에 하드코딩 하지 않기 위해)"""
from pathlib import Path

# 프로젝트 루트 경로
BASE_DIR = Path(__file__).resolve().parent.parent

# 경로 설정
PDF_PATH = BASE_DIR / "2312.10997v5.pdf" #지식 베이스pdf
STORE_DIR = BASE_DIR / "store" # 색인 결과 저장 폴더
CHUNKS_PATH = STORE_DIR / "chunks.json" # 잘라놓은 텍스트 조각들
EMBEDDINGS_PATH = STORE_DIR / "embeddings.npy" # 각 조각의 벡터

# 청킹 설정: 글자 수 기준으로 자른다
CHUNK_SIZE = 500 # 한 조각(청크)의 최대 글자 수
CHUNK_OVERLAP = 50 # 인접한 조각끼리 겹치는 글자 수 (문장 잘림 방지)

# 임베딩 모델 (다국어 -> 한국어 질문으로 영어 문서 검색 가능)
EMBED_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"

# 검색 설정
TOP_K = 8 # 가장 관련 높은 상위 4개 조각 검색

# DeepSeek API (OpenAI와 호환되는 형식)
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-v4-flash"