import pathlib
import sys

from loguru import logger

sys.path.insert(0, str(pathlib.Path(__file__).parent))
logger.remove()
logger.add(sys.stderr, level="WARNING")
