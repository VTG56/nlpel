from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    gemini_api_key: str = ""
    max_file_size_mb: int = 10
    max_text_length: int = 50000
    cors_origins: str = "http://localhost:5173,http://localhost:3000"

    detection_model_path: str = "../ml/models/deberta-propaganda-final/best"
    technique_model_path: str = "../ml/models/deberta-technique-balanced/best"
    technique_label_map_path: str = "../ml/processed/techniques_final/label_map.json"
    argument_model_path: str = "../ml/models/electra-argument-extractor/best"
    stance_model_path: str = "../ml/models/electra-stance-classifier/best"
    inference_device: str = "cpu"
    detection_threshold: float = 0.40

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

def get_settings() -> Settings:
    return Settings()
