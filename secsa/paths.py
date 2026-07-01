"""Project-relative default paths used by SECSA entrypoints."""

from __future__ import annotations

from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent

DEFAULT_DBE_RAW_DIR = "data/raw/dbe_kt22/2_DBE_KT22_datafiles_100102_csv"
DEFAULT_DBE_GRAPH_PATH = "artifacts/graphs/dbe_builder_graph.json"
DEFAULT_EMBEDDING_CACHE_DIR = "artifacts/cache/embeddings"

DEFAULT_LEGACY_GRAPH_PATH = "archive/legacy/graphs/secsa_student_evidence_graph.json"
DEFAULT_LEGACY_PHYSICS_DATA_PATH = "archive/legacy/physics/physics_data.json"
