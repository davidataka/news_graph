from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

load_dotenv()


class Settings(BaseSettings):
    vllm_base_url: str
    vllm_api_key: str
    vllm_model: str
    vllm_max_concurrent_requests: int = 15

    vllm_base_url_embeddings: str
    vllm_api_key_embeddings: str
    vllm_model_embeddings: str
    vllm_max_concurrent_requests_embeddings: int = 15

    parsing_api_url: str

    neo4j_pass: str
    neo4j_user: str
    neo4j_base_url: str

    model_config = SettingsConfigDict()


settings = Settings()
