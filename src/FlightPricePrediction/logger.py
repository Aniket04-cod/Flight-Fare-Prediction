import logging
from datetime import datetime

from src.FlightPricePrediction.config import LOG_DIR

LOG_FILE = f"{datetime.now().strftime('%Y_%m_%d_%H_%M_%S')}.log"
LOG_FILEPATH = LOG_DIR / LOG_FILE


class _LazyFileHandler(logging.FileHandler):
    """Creates logs/ on the first record, not on import (the API and tests
    used to leave an empty log file behind for every process)."""

    def _open(self):
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        return super()._open()


_handler = _LazyFileHandler(LOG_FILEPATH, delay=True, encoding="utf-8")
_handler.setFormatter(logging.Formatter("[%(asctime)s] %(lineno)d %(name)s - %(levelname)s - %(message)s"))

logging.basicConfig(level=logging.INFO, handlers=[_handler])
