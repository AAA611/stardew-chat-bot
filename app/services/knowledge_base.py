import asyncio
import re

from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import Settings
from app.models.schemas import SourceDocument


SUPPORTED_EXTENSIONS = {".md", ".txt", ".log"}


class KnowledgeBaseService:
    def __init__(self, settings: Settings, embeddings: Embeddings) -> None:
        self.settings = settings
        self.embeddings = embeddings
        self.knowledge_dir = settings.knowledge_base_dir
        self.index_dir = settings.faiss_index_dir / self._slugify_model_name(
            settings.ollama_embedding_model
        )
        self.vector_store: FAISS | None = None
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )

    async def initialize(self) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        if await asyncio.to_thread(self._index_exists):
            self.vector_store = await asyncio.to_thread(
                FAISS.load_local,
                str(self.index_dir),
                self.embeddings,
                allow_dangerous_deserialization=True,
            )
            return

        await self.rebuild_index()

    async def rebuild_index(self) -> None:
        documents = await asyncio.to_thread(self._load_documents)
        chunks = await asyncio.to_thread(self.splitter.split_documents, documents)
        for chunk_index, chunk in enumerate(chunks):
            chunk.metadata["chunk_index"] = chunk_index

        self.vector_store = await asyncio.to_thread(
            FAISS.from_documents,
            chunks,
            self.embeddings,
        )
        await asyncio.to_thread(self.vector_store.save_local, str(self.index_dir))

    async def retrieve_context(
        self, question: str, top_k: int | None = None
    ) -> tuple[str, list[SourceDocument]]:
        documents = await self.search(question, top_k=top_k)
        context = "\n\n".join(
            [
                f"Source: {doc.metadata.get('source', 'unknown')} "
                f"(chunk {doc.metadata.get('chunk_index', index)})\n{doc.page_content}"
                for index, doc in enumerate(documents)
            ]
        )
        sources = [
            SourceDocument(
                source=doc.metadata.get("source", "unknown"),
                chunk_index=doc.metadata.get("chunk_index", index),
                content=doc.page_content,
            )
            for index, doc in enumerate(documents)
        ]
        return context, sources

    async def search(self, question: str, top_k: int | None = None) -> list[Document]:
        if self.vector_store is None:
            await self.initialize()

        return await asyncio.to_thread(
            self.vector_store.similarity_search,
            question,
            top_k or self.settings.retrieval_top_k,
        )

    def _index_exists(self) -> bool:
        return (self.index_dir / "index.faiss").exists() and (
            self.index_dir / "index.pkl"
        ).exists()

    def _load_documents(self) -> list[Document]:
        if not self.knowledge_dir.exists():
            raise RuntimeError(
                f"Knowledge base directory does not exist: {self.knowledge_dir}"
            )

        documents: list[Document] = []
        for file_path in sorted(self.knowledge_dir.rglob("*")):
            if not file_path.is_file() or file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue

            loader = TextLoader(str(file_path), encoding="utf-8")
            file_documents = loader.load()
            for document in file_documents:
                document.metadata["source"] = str(file_path.relative_to(self.knowledge_dir))
            documents.extend(file_documents)

        if not documents:
            raise RuntimeError(
                f"No supported documents were found under {self.knowledge_dir}."
            )

        return documents

    @staticmethod
    def _slugify_model_name(model_name: str) -> str:
        return re.sub(r"[^a-zA-Z0-9._-]+", "-", model_name)
