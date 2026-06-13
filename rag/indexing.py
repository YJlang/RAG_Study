""" pdf -> 텍스트 -> 청크(조각) -> 벡터 -> 저장
이 파일을 한 번 실행하면 store/ 폴더에 chunks.json, embeddings.npy 파일이 생김
실행: python -m rag.indexing   (프로젝트 루트에서)
"""

import json
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

from rag import config


def load_pdf_text(pdf_path):
    # pdf의 모든 페이지에서 텍스트를 뽑아 하나의 긴 문자열로 합친다.
    reader = PdfReader(pdf_path)
    # 페이지마다 텍스트 추출 (추출 실패한 페이지는 빈 문자열)
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(pages)


def split_into_chunks(text, size, overlap):
    """긴 텍스트를 size 글자씩 자른다. 단, overlap 만큼 겹쳐서 자른다."""
    # 겹치는 이유: 조각 경계에서 문장이 뚝 끊겨 의미가 사라지는 걸 줄이기 위해서.
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        chunk = text[start:end].strip()
        if chunk:                       # 공백뿐인 조각은 버린다
            chunks.append(chunk)
        start += size - overlap         # overlap 만큼 덜 전진 -> 다음 조각과 겹침
    return chunks


def main():
    # 1. pdf 읽기
    print("PDF 읽는 중....")
    text = load_pdf_text(config.PDF_PATH)
    print(f"    전체 글자 수: {len(text):,}")

    # 2. 청크로 자르기
    chunks = split_into_chunks(text, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
    print(f"    만들어진 청크 개수: {len(chunks)}")

    # 3. 임베딩 모델 로드 -> 모든 청크를 한꺼번에 벡터로 변환
    print("임베딩 계산 중... (처음엔 모델 다운로드로 시간이 좀 걸림)")
    model = SentenceTransformer(config.EMBED_MODEL)
    embeddings = model.encode(chunks, show_progress_bar=True)
    embeddings = np.array(embeddings, dtype=np.float32)
    print(f"    벡터 모양: {embeddings.shape} <- (청크 수 * 벡터 차원 수)")

    # 4. 저장 (다음에 또 계산하지 않도록)
    config.STORE_DIR.mkdir(exist_ok=True)
    with open(config.CHUNKS_PATH, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
    np.save(config.EMBEDDINGS_PATH, embeddings)
    print(f"저장 완료: {config.CHUNKS_PATH} , {config.EMBEDDINGS_PATH}")


if __name__ == "__main__":
    main()
