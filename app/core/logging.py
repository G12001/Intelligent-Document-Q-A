import logging
import os
import sys

from dotenv import load_dotenv

load_dotenv()


def is_development() -> bool:
    """Return True when running in a development environment."""
    env = os.getenv("APP_ENV", "development").strip().lower()
    return env in {"dev", "development", "local"}


def configure_logging() -> logging.Logger:
    """Configure console logging for the application."""
    log_level_name = os.getenv(
        "LOG_LEVEL",
        "DEBUG" if is_development() else "INFO",
    ).upper()
    log_level = getattr(logging, log_level_name, logging.INFO)

    app_logger = logging.getLogger("app")
    app_logger.setLevel(log_level)
    app_logger.propagate = False

    if not app_logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setLevel(log_level)
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
        )
        handler.setFormatter(formatter)
        app_logger.addHandler(handler)

    return app_logger


def get_logger(name: str) -> logging.Logger:
    """Return a logger under the configured 'app' namespace."""
    configure_logging()
    if name == "app" or name.startswith("app."):
        return logging.getLogger(name)
    return logging.getLogger(f"app.{name}")


def log_exception(
    logger: logging.Logger,
    message: str,
    exc: BaseException,
    *args,
) -> None:
    """Log an error to the console, including full traceback in development."""
    logger.error(
        f"{message}: %s",
        *args,
        exc,
        exc_info=exc if is_development() else False,
    )
