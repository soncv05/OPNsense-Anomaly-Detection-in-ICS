import configparser
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from . import DEFAULT_CONFIG, DEFAULT_MODEL_DIR, DEFAULT_DB_PATH, DEFAULT_STATUS_PATH


def _seconds(ms):
    """flow_interval_ms of the rendered template -> seconds, None (window of the model) when empty or invalid."""
    try:
        value = float(str(ms).strip()) / 1000
    except ValueError:
        return None
    return value if 0 < value <= 60 else None


@dataclass
class Settings:
    model_id: str = ''
    interface: str = ''
    capture_filter: str = ''
    flow_interval: Optional[float] = None    # seconds; None: the window the model was trained with
    log_normal: bool = False
    retention: int = 200000
    model_dir: Path = Path(DEFAULT_MODEL_DIR)
    db_path: Path = Path(DEFAULT_DB_PATH)
    status_path: Path = Path(DEFAULT_STATUS_PATH)

    @staticmethod
    def from_ini(path):
        cfg = configparser.ConfigParser(interpolation=None)
        if not cfg.read(path):
            raise FileNotFoundError('configuration file %s not found' % path)
        g = cfg['general'] if cfg.has_section('general') else {}
        p = cfg['paths'] if cfg.has_section('paths') else {}
        return Settings(
            model_id=g.get('model_id', '').strip(),
            interface=g.get('interface', '').strip(),
            capture_filter=g.get('capture_filter', '').strip(),
            flow_interval=_seconds(g.get('flow_interval_ms', '')),
            log_normal=str(g.get('log_normal', '0')).strip() == '1',
            retention=int(g.get('retention', '200000') or 200000),
            model_dir=Path(p.get('model_dir', DEFAULT_MODEL_DIR)),
            db_path=Path(p.get('db_path', DEFAULT_DB_PATH)),
            status_path=Path(p.get('status_path', DEFAULT_STATUS_PATH)),
        )

    @staticmethod
    def load(path=DEFAULT_CONFIG):
        """Rendered settings, or defaults when the template has not been generated yet."""
        try:
            return Settings.from_ini(path)
        except (FileNotFoundError, ValueError, configparser.Error):
            return Settings()
