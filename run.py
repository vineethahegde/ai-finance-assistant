"""
Application entrypoint.
Initializes LangSmith tracing, builds the RAG vector store if needed,
then launches the Streamlit app.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def main() -> None:
    # Load environment and configure LangSmith tracing
    from src.core.config import get_settings

    settings = get_settings()
    settings.setup_langsmith()

    print(f"[run.py] LangSmith tracing: {settings.langchain_tracing_v2}")
    print(f"[run.py] LangSmith project: {settings.langchain_project}")

    # Pre-build ChromaDB collection if not already done
    print("[run.py] Initializing RAG vector store...")
    try:
        from src.rag.ingest import get_or_build_collection

        collection = get_or_build_collection()
        print(f"[run.py] ChromaDB ready — {collection.count()} chunks indexed.")
    except Exception as exc:
        print(f"[run.py] WARNING: RAG initialization failed: {exc}")
        print("[run.py] The app will still work but without RAG context.")

    # Launch Streamlit
    app_path = Path(__file__).parent / "src" / "web_app" / "app.py"
    print(f"[run.py] Launching Streamlit at {app_path}")
    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", str(app_path), "--server.port=8501"],
        check=False,
    )


if __name__ == "__main__":
    main()
