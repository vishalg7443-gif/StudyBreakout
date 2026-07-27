import os
from typing import Any, Dict, List, Optional

from openai import AzureOpenAI
from dotenv import load_dotenv


class AzureService:
    """Azure OpenAI helper.

    Notes:
    - Never prints keys or endpoints.
    - Missing credentials produce helpful errors instead of crashing.
    """

    def __init__(self):
        # Load environment variables from .env if present.
        # IMPORTANT: do not print or log secrets.
        load_dotenv()

        # Load required variables (from existing .env).
        self.endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
        self.api_key = os.getenv("AZURE_OPENAI_API_KEY")
        self.deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT")
        self.embedding_model = os.getenv("AZURE_OPENAI_EMBEDDING_MODEL")
        self.tts_model = os.getenv("AZURE_OPENAI_TTS_MODEL")
        self.transcribe_model = os.getenv("AZURE_OPENAI_TRANSCRIBE_MODEL")
        self.image_model = os.getenv("AZURE_OPENAI_IMAGE_MODEL")

        # Allow an existing project setting to override API version.
        # If not set, use the required default.
        self.api_version = os.getenv("AZURE_OPENAI_API_VERSION") or "2024-05-01-preview"

        self._client: Optional[AzureOpenAI] = None

    def credentials_present(self) -> bool:
        required = [
            "AZURE_OPENAI_ENDPOINT",
            "AZURE_OPENAI_API_KEY",
            "AZURE_OPENAI_DEPLOYMENT",
            "AZURE_OPENAI_EMBEDDING_MODEL",
        ]
        return all(bool(os.getenv(k)) for k in required)

    def _missing_credentials_error(self) -> str:
        required = [
            "AZURE_OPENAI_ENDPOINT",
            "AZURE_OPENAI_API_KEY",
            "AZURE_OPENAI_DEPLOYMENT",
            "AZURE_OPENAI_EMBEDDING_MODEL",
        ]
        missing = [k for k in required if not os.getenv(k)]
        if not missing:
            return ""
        return (
            "Missing Azure OpenAI configuration: "
            + ", ".join(missing)
            + ". Please check your .env file (do not share secrets)."
        )

    def _get_client(self) -> AzureOpenAI:
        if not self.credentials_present():
            raise RuntimeError(self._missing_credentials_error())

        if self._client is None:
            # Create an AzureOpenAI client.
            # IMPORTANT: do not log endpoint or keys.
            self._client = AzureOpenAI(
                azure_endpoint=self.endpoint,
                api_key=self.api_key,
                api_version=self.api_version,
            )
        return self._client

    def test_chat_connection(self) -> Dict[str, Any]:
        """Test chat completion works (no temperature/top_p set)."""
        try:
            client = self._get_client()
            resp = client.chat.completions.create(
                model=self.deployment,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": "Say 'ok' only."},
                ],
                # Do not set temperature or top_p.
            )
            content = resp.choices[0].message.content if resp.choices else ""
            return {"ok": True, "message": content.strip()}
        except Exception as e:
            return {"ok": False, "error": str(e)}

    def test_embedding_connection(self) -> Dict[str, Any]:
        """Test embeddings endpoint works."""
        try:
            client = self._get_client()
            resp = client.embeddings.create(
                model=self.embedding_model,
                input=["test"],
            )
            # Basic sanity check
            vec = resp.data[0].embedding if resp.data else []
            return {"ok": True, "dim": len(vec)}
        except Exception as e:
            return {"ok": False, "error": str(e)}

    def create_chat_completion(
        self,
        messages: List[Dict[str, str]],
        response_format: Optional[Dict[str, Any]] = None,
    ) -> Any:
        """Create a chat completion using the configured deployment."""
        client = self._get_client()
        kwargs: Dict[str, Any] = {
            "model": self.deployment,
            "messages": messages,
        }
        if response_format is not None:
            kwargs["response_format"] = response_format
        # Do not set temperature or top_p.
        return client.chat.completions.create(**kwargs)

    def create_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Create embeddings for a list of texts."""
        client = self._get_client()
        resp = client.embeddings.create(model=self.embedding_model, input=texts)
        # Return embeddings in the same order as input.
        return [item.embedding for item in resp.data]
