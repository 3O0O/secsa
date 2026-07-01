import secsa_kg_modules


def test_kg_embedder_uses_configured_sentence_transformer_cache(monkeypatch, tmp_path):
    calls = []

    class FakeSentenceTransformer:
        def __init__(self, model_name, cache_folder=None):
            calls.append({"model_name": model_name, "cache_folder": cache_folder})

        def encode(self, texts, show_progress_bar=True):
            return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(secsa_kg_modules, "SentenceTransformer", FakeSentenceTransformer)

    embedder = secsa_kg_modules.KGEmbedder(
        model_name="local-mini",
        cache_dir=str(tmp_path / "cache"),
    )

    assert embedder.model_name == "local-mini"
    assert embedder.cache_dir == str(tmp_path / "cache")
    assert calls == [{"model_name": "local-mini", "cache_folder": str(tmp_path / "cache")}]


def test_kg_embedder_reports_missing_model_cache(monkeypatch, tmp_path):
    class MissingSentenceTransformer:
        def __init__(self, model_name, cache_folder=None):
            raise OSError("Cannot find requested files in cache")

    monkeypatch.setattr(secsa_kg_modules, "SentenceTransformer", MissingSentenceTransformer)

    cause = object()
    try:
        secsa_kg_modules.KGEmbedder(
            model_name="missing-mini",
            cache_dir=str(tmp_path / "cache"),
        )
    except secsa_kg_modules.EmbeddingModelUnavailable as exc:
        message = str(exc)
        cause = exc.__cause__
    else:
        raise AssertionError("Expected EmbeddingModelUnavailable")

    assert "missing-mini" in message
    assert "--allow-model-download" in message
    assert cause is None
