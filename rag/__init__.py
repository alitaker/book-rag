"""RAG locale: Qdrant + LDA + Contextual Retrieval + reranker."""
from .config import Config, load_config, setup_logging

__all__ = ["Config", "load_config", "setup_logging"]
__version__ = "1.11.1"
