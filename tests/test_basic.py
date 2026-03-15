"""Basic tests for langchain-gpubridge — require a valid API key."""

import pytest


def test_import():
    from langchain_gpubridge import ChatGPUBridge, GPUBridgeEmbeddings, GPUBridgeLLM
    assert ChatGPUBridge is not None
    assert GPUBridgeEmbeddings is not None
    assert GPUBridgeLLM is not None


def test_llm_invoke(api_key: str):
    """Test LLM call. Requires GPUBRIDGE_API_KEY env var."""
    import os
    key = os.environ.get("GPUBRIDGE_API_KEY", api_key)
    if not key:
        pytest.skip("No GPUBRIDGE_API_KEY set")

    from langchain_gpubridge import GPUBridgeLLM
    llm = GPUBridgeLLM(api_key=key, max_tokens=10)
    result = llm.invoke("Say hello in one word.")
    assert isinstance(result, str)
    assert len(result) > 0


def test_embeddings(api_key: str):
    """Test embeddings. Requires GPUBRIDGE_API_KEY env var."""
    import os
    key = os.environ.get("GPUBRIDGE_API_KEY", api_key)
    if not key:
        pytest.skip("No GPUBRIDGE_API_KEY set")

    from langchain_gpubridge import GPUBridgeEmbeddings
    embeddings = GPUBridgeEmbeddings(api_key=key)
    result = embeddings.embed_query("test query")
    assert isinstance(result, list)
    assert len(result) > 0
    assert all(isinstance(x, float) for x in result)
