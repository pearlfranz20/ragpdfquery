from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Database
    database_url: str = "postgresql+psycopg://rag:rag@localhost:5432/rag"

    # Providers
    llm_provider: str = "openai"          # "openai" | "bedrock"
    embedding_provider: str = "openai"    # "openai" | "bedrock"

    # OpenAI
    openai_api_key: str = ""
    openai_chat_model: str = "gpt-4o"
    openai_embedding_model: str = "text-embedding-3-large"
    # text-embedding-3-* models accept a `dimensions` parameter; 1536 keeps the
    # vectors under pgvector's 2000-dim index limit (see db/init.sql).
    openai_embedding_dim: int = 1536

    # Bedrock
    aws_region: str = "us-east-1"
    aws_access_key_id: str = ""
    aws_secret_access_key: str = ""
    bedrock_chat_model_id: str = "anthropic.claude-3-5-sonnet-20241022-v2:0"
    bedrock_embedding_model_id: str = "amazon.titan-embed-text-v2:0"
    bedrock_embedding_dim: int = 1024

    # OCR
    use_textract: bool = False
    textract_s3_bucket: str = ""

    # Ingestion
    chunking_strategy: str = "recursive"  # recursive | section | page | semantic
    chunk_size_tokens: int = 500
    chunk_overlap_tokens: int = 75
    ingest_max_workers: int = 8
    max_upload_size_bytes: int = 50 * 1024 * 1024

    # Retrieval
    retrieval_top_k: int = 8
    retrieval_min_similarity: float = 0.25

    # Tool calling: the planner decides how to retrieve (search / list documents / read pages)
    enable_tool_calling: bool = True
    tool_max_rounds: int = 3            # plan -> tools -> plan ... at most this many tool rounds
    tool_max_calls_per_round: int = 2
    tool_max_top_k: int = 20
    tool_max_pages: int = 10

    # Hallucination / eval
    enable_inline_faithfulness_check: bool = True
    faithfulness_threshold: float = 0.6
    deepeval_model: str = "gpt-4o-mini"

    log_level: str = "INFO"

    @property
    def embedding_dim(self) -> int:
        return (
            self.openai_embedding_dim
            if self.embedding_provider == "openai"
            else self.bedrock_embedding_dim
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
