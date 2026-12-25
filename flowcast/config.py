from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]

def load_config():
    with (ROOT / "config.yaml").open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)

def project_path(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT / path
