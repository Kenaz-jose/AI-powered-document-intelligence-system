from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever
from config.settings import settings
import logging

logger = logging.getLogger(__name__)


class RetrieverBuilder:

    def __init__(self):
        """
        Initialize BGE embeddings.
        """

        self.embeddings = HuggingFaceEmbeddings(
            model_name="BAAI/bge-base-en-v1.5",
            model_kwargs={
                "device": "cpu"
            },
            encode_kwargs={
                "normalize_embeddings": True
            }
        )

    def build_hybrid_retriever(self, docs):
        """
        Build a hybrid retriever using
        BM25 + Chroma Vector Search.
        """

        try:

            vector_store = Chroma.from_documents(
                documents=docs,
                embedding=self.embeddings,
                persist_directory=settings.CHROMA_DB_PATH
            )

            logger.info(
                "Vector store created successfully."
            )

            bm25 = BM25Retriever.from_documents(
                docs
            )

            logger.info(
                "BM25 retriever created successfully."
            )

            vector_retriever = (
                vector_store.as_retriever(
                    search_kwargs={
                        "k":
                        settings.VECTOR_SEARCH_K
                    }
                )
            )

            logger.info(
                "Vector retriever created successfully."
            )

            hybrid_retriever = (
                EnsembleRetriever(
                    retrievers=[
                        bm25,
                        vector_retriever
                    ],
                    weights=
                    settings.HYBRID_RETRIEVER_WEIGHTS
                )
            )

            logger.info(
                "Hybrid retriever created successfully."
            )

            return hybrid_retriever

        except Exception as e:

            logger.error(
                f"Failed to build retriever: {e}"
            )

            raise