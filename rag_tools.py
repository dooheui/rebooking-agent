"""[변경] 문서·검색 도구 설명만 수정. 8장 policy_rag.py와 같은 RAG 구조(조항 분할·출처 표시 유지)."""
from functools import lru_cache
from pathlib import Path
import re

from dotenv import load_dotenv
from langchain.tools import tool
from langchain_community.document_loaders import PyMuPDFLoader, TextLoader
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings

import config


def split_articles(docs):
    """조항 번호(1.1 등)부터 다음 조항 전까지 보존. 페이지 경계도 이어 붙임."""
    text = ""
    spans = []
    for d in docs:
        start = len(text)
        text += d.page_content + "\n"
        spans.append((start, len(text), d.metadata))
    starts = list(re.finditer(r"(?m)^\s*(\d+\.\d+)\s+", text))
    if not starts:
        raise ValueError("조항 번호를 찾지 못함. '1.1 조항 이름: 내용' 형식으로 문서를 작성하세요.")
    result = []
    for i, m in enumerate(starts):
        end = starts[i+1].start() if i+1 < len(starts) else len(text)
        content = text[m.start():end].strip()
        # 다음 장 제목은 조항 내용이 아니므로 제거
        content = re.split(r"(?m)^제\d+장\s", content)[0].strip()
        meta = next(dict(md) for a, b, md in spans if a <= m.start() < b)
        meta["article"] = m.group(1)
        result.append(Document(page_content=content, metadata=meta))
    return result


@lru_cache(maxsize=1)
def build_store():
    # 실제 모델 호출이 일어나는 부분. 최초 검색 시 인덱싱, 프로세스 종료하면 사라짐.
    load_dotenv(config.ROOT / ".env")
    path = str(config.DOC_FILE)
    docs = (PyMuPDFLoader(path).load() if Path(path).suffix.lower() == ".pdf"
            else TextLoader(path, encoding="utf-8").load())
    if not docs or not any(d.page_content.strip() for d in docs):
        raise ValueError("문서 내용이 비어 있음. PDF 페이지 수·텍스트를 확인하세요.")
    chunks = split_articles(docs)  # 9장에서는 완전한 조항을 유지. 5장 크기 실험과 구분
    return InMemoryVectorStore.from_documents(
        chunks, embedding=GoogleGenerativeAIEmbeddings(model=config.EMBED_MODEL)
    )


@tool
def search_policy(query: str) -> str:
    """입실 거절 대응 문서에서 NOL 고객센터 경로·환불 문의 절차·입실 제한·가상 예약 규칙을 검색한다. 규정 근거가 필요한 답변 전에 사용한다."""  # [변경]
    found = build_store().similarity_search(query, k=config.TOP_K)
    parts = []
    for d in found:
        name = Path(d.metadata.get("source", str(config.DOC_FILE))).stem
        page = f" {d.metadata['page'] + 1}쪽" if "page" in d.metadata else ""
        parts.append(f"[{name}{page}] {d.page_content}")
    return "\n\n".join(parts) or "검색 결과 없음"
