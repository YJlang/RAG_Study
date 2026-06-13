""" 전체를 연결한 CLI 챗봇.
질문 입력 -> 검색 -> 생성 -> 답변과 '근거로 쓴 자료'를 함께 출력.
실행: python -m rag.main   (먼저 python -m rag.indexing 을 한 번 실행해 두었어야 함)
"""

from rag.retrieval import retrieve
from rag.generate import generate


def main():
    print("논문 Q&A 챗봇입니다. (종료하려면 빈 줄에서 Enter)\n")
    while True:
        question = input("질문> ").strip()
        if not question:        # 빈 줄이면 종료
            break

        # 1) 검색: 질문과 관련된 청크 가져오기
        retrieved = retrieve(question)

        # 2) 생성: 그 청크들을 근거로 답변 만들기
        answer = generate(question, retrieved)

        # 3) 출력: 답변 + 어떤 자료를 근거로 썼는지 (RAG의 '추적 가능성')
        print(f"\n답변: {answer}\n")
        print("─ 근거로 참고한 자료 ─")
        for i, (score, chunk) in enumerate(retrieved):
            preview = chunk[:80].strip().replace("\n", " ")
            print(f"  [자료 {i + 1}] 유사도 {score:.3f} | {preview}...")
        print()


if __name__ == "__main__":
    main()
