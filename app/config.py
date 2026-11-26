import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

    QDRANT_URL = os.getenv("QDRANT_CLUSTER_ENDPOINT")
    QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")

    QDRANT_COLLECTION_NAME = os.getenv(
        "QDRANT_COLLECTION_NAME",
        "enterprise_rag"
    )

    LITELLM_BASE_URL = os.getenv(
        "LITELLM_BASE_URL",
        "http://localhost:4000/v1"
    ).rstrip("/")

    LITELLM_API_KEY = os.getenv("LITELLM_API_KEY")

    LITELLM_MODEL = os.getenv(
        "LITELLM_MODEL",
        "groq-rag"
    )


settings = Settings()