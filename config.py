import os
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
APP_ENV = os.getenv("APP_ENV", "development")
APP_TITLE = "全渠道电商商品运营 AI Agent"

_configured_sample_path = Path(
    os.getenv("SAMPLE_DATA_PATH", "data/sample_sales.csv")
)
SAMPLE_DATA_PATH = (
    _configured_sample_path
    if _configured_sample_path.is_absolute()
    else BASE_DIR / _configured_sample_path
)
ANALYST_PROMPT_PATH = BASE_DIR / "prompts" / "analyst.txt"

AGENT_PROMPT_PATH = BASE_DIR / "prompts" / "agent.txt"
