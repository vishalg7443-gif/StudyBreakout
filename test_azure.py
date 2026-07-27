"""Quick manual test for Azure OpenAI chat + embeddings.

Run:
  python test_azure.py

This script never prints keys or endpoints.
"""

from services.azure_service import AzureService


def main():
    azure = AzureService()

    if not azure.credentials_present():
        print("Azure credentials are missing. Fix your .env and try again.")
        # Helpful error message (does not include secrets)
        try:
            # Accessing internal helper is fine for a local test.
            print(azure._missing_credentials_error())  # noqa: SLF001
        except Exception:
            pass
        return

    chat = azure.test_chat_connection()
    print("Chat connection:", "OK" if chat.get("ok") else "FAIL")
    if not chat.get("ok"):
        print("Error:", chat.get("error"))

    emb = azure.test_embedding_connection()
    print("Embeddings connection:", "OK" if emb.get("ok") else "FAIL")
    if not emb.get("ok"):
        print("Error:", emb.get("error"))


if __name__ == "__main__":
    main()
