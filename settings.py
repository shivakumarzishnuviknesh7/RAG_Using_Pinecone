# Settings + env vars
# - Reads from .env (OpenAI, Pinecone keys, etc.)
# - Validates configs



from dotenv import load_dotenv
from pydantic import BaseSettings, Field, validator

# Load .env file for local dev
load_dotenv()


class Settings(BaseSettings):
    # --- App metadata ---
    APP_NAME: str = "Clara-RAG"
    APP_ENV: str = Field(default="dev", description="dev | staging | prod")

    # --- Pinecone ---
    PINECONE_API_KEY: str
    PINECONE_INDEX: str

    # --- Embeddings ---
    EMBEDDING_PROVIDER: str = "openai"
    EMBEDDING_MODEL: str = "text-embedding-3-small"
    EMBED_DIM: int = 1536
    EMBED_BATCH_SIZE: int = 100

    # --- OpenAI ---
    OPENAI_API_KEY: str

    # --- LLM ---
    LLM_PROVIDER: str = "openai"
    LLM_MODEL: str = "gpt-4o-mini"
    MAX_CONTEXT_TOKENS: int = 3000
    MAX_OUTPUT_TOKENS: int = 500

    # --- RAG defaults ---
    DEFAULT_TOP_K: int = 8
    WINDOW_NEIGHBORS: int = 1
    CONTEXT_CHAR_LIMIT: int = 4000

    # --- Privacy & logging ---
    SCRUB_PII: bool = True
    LOG_LEVEL: str = "INFO"

    # --- Namespaces ---
    NAMESPACE_STRATEGY: str = Field(default="per_user", description="per_user or global")

    @validator("NAMESPACE_STRATEGY")
    def check_namespace_strategy(cls, v):
        if v not in {"per_user", "global"}:
            raise ValueError("NAMESPACE_STRATEGY must be 'per_user' or 'global'")
        return v

    @validator("EMBED_DIM")
    def check_embed_dim(cls, v, values):
        if values.get("EMBEDDING_MODEL") == "text-embedding-3-large" and v != 3072:
            raise ValueError("Embedding dimension must be 3072 for text-embedding-3-large")
        if values.get("EMBEDDING_MODEL") == "text-embedding-3-small" and v != 1536:
            raise ValueError("Embedding dimension must be 1536 for text-embedding-3-small")
        return v


settings = Settings()
