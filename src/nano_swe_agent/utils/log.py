import logging


def _setup_logger() -> None:
    logger = logging.getLogger("nano_swe_agent")
    logger.setLevel(logging.DEBUG)
    handler = logging.StreamHandler()
    formatter = logging.Formatter("%(name)s: %(levelname)s: %(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)


_setup_logger()
logger = logging.getLogger("nano_swe_agent")

__all__ = ["logger"]
