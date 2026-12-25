from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:3b"
    ollama_temperature: float = 0.1
    ollama_num_ctx: int = 16384

    # Remote debugging / CDP connection to an already-running Chrome instance
    cdp_url: str = "http://localhost:9222"
    reuse_existing_tab: bool = True
    navigate_on_start: bool = False

    # Kept for backwards compatibility / fallback launch if needed
    headless: bool = False
    browser_timeout_ms: int = 15000
    max_steps: int = 1337
    max_dom_elements: int = 80

    # Local text/markdown files included in every prompt
    data_dir: str = "data"
    max_data_chars: int = 4000


settings = Settings()