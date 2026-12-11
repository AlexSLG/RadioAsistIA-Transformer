"""Configuración del ai-service (todo por variables de entorno)."""
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=None, extra="ignore", protected_namespaces=())

    # Infraestructura
    database_url: str = "postgresql://radioasist:radioasist@db:5432/radioasist"
    images_dir: str = "/data/images"
    ai_data_dir: str = "/data/ai"
    demo_dir: str = "/demo_images"
    project_data_dir: str = "/project_data"
    reports_dir: str = "/reports"

    # Dispositivo
    device: str = "cpu"  # cpu | cuda
    torch_threads: int = 0  # 0 = automático

    # Modelos
    biomedclip_model: str = "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
    text_embed_model: str = "intfloat/multilingual-e5-small"
    model_version: str = "radioasist-0.1.0"
    findings_config: str = "/app/config/findings.yaml"
    probe_path: str = "/app/models/probe_v1.pt"
    knowledge_dir: str = "/app/knowledge"
    heatmap_method: str = ""  # vacío = usar el valor de findings.yaml
    rag_k: int = 0  # 0 = usar el valor de findings.yaml

    # LLM (Ollama en contenedor)
    ollama_base_url: str = "http://ollama:11434"
    llm_model: str = "qwen2.5:1.5b-instruct"
    llm_timeout_s: float = 60.0
    llm_num_ctx: int = 4096

    # Datos (indexer / evaluación)
    hf_dataset: str = "ykumards/open-i"
    n_index_samples: int = 2500
    n_test_samples: int = 400
    n_demo_images: int = 10
    seed: int = 42
    eval_report_samples: int = 30
    eval_bertscore_model: str = "distilbert-base-uncased"


@lru_cache
def get_settings() -> Settings:
    return Settings()
