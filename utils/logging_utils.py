import os
import logging
import sys


def setup_logger(log_dir: str, experiment_name: str) -> logging.Logger:
    """
    Sets up a logger that outputs to both python console and local file.
    Args:
        log_dir: Directory where logs should be written.
        experiment_name: Name of log file.
    Returns:
        Configured logging.Logger instance.
    """
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"{experiment_name}.log")

    logger = logging.getLogger(experiment_name)
    logger.setLevel(logging.INFO)

    # Avoid duplicate handlers if logger was already initialized
    if logger.hasHandlers():
        logger.handlers.clear()

    # Formatter: timestamp | loglevel | message
    formatter = logging.Formatter(
        "[%(asctime)s] %(levelname)s [%(name)s]: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # Console Handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # File Handler
    file_handler = logging.FileHandler(log_path, mode='w', encoding='utf-8')
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger
