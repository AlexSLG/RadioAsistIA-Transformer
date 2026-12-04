from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")

    database_url: str = "postgresql+psycopg://radioasist:radioasist@db:5432/radioasist"
    ai_service_url: str = "http://ai-service:8001"
    jwt_secret: str = ""
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 480
    cors_origins: str = "http://localhost:8088"
    max_upload_mb: int = 10
    images_dir: str = "/data/images"
    demo_dir: str = "/demo_images"

    demo_medico_password: str = ""
    demo_asistente_password: str = ""
    demo_paciente_password: str = ""
    demo_admin_password: str = ""

    @property
    def cors_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
