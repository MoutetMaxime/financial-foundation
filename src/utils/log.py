import logging
import sys
from typing import Optional, Union
from datetime import datetime

class Colors:
    RED = '\033[91m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    MAGENTA = '\033[95m'
    CYAN = '\033[96m'
    WHITE = '\033[97m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'
    RESET = '\033[0m'
    GRAY = '\033[90m'
    LIGHT_BLUE = '\033[94m'
    LIGHT_GREEN = '\033[92m'
    LIGHT_RED = '\033[91m'
    LIGHT_YELLOW = '\033[93m'
    LIGHT_MAGENTA = '\033[95m'

class Formatter(logging.Formatter):
    LEVEL_COLORS = {
        logging.DEBUG: Colors.BLUE + Colors.BOLD,
        logging.INFO: Colors.LIGHT_GREEN,
        logging.WARNING: Colors.LIGHT_YELLOW,
        logging.ERROR: Colors.LIGHT_RED,
        logging.CRITICAL: Colors.LIGHT_MAGENTA + Colors.BOLD,
    }
    
    def format(self, record: logging.LogRecord) -> str:
        timestamp = datetime.now().strftime("%H:%M:%S")
        
        level_name = record.levelname
        level_color = self.LEVEL_COLORS.get(record.levelno, Colors.WHITE)
        
        # Format each element with different colors
        time_part = f"{Colors.GRAY}{timestamp}{Colors.RESET}"
        level_part = f"{level_color}{level_name:<8}{Colors.RESET}"
        message_part = f"{Colors.WHITE}{record.getMessage()}{Colors.RESET}"

        separator = f"{Colors.GRAY}|{Colors.RESET}"
        
        # Assemble the log line
        return f"{level_part}{separator}{time_part}{separator} {message_part}"

def get_logger(level: Optional[Union[str, int]] = None) -> logging.Logger:
    logger = logging.getLogger("earnings_ai")
    
    if level is not None:
        if isinstance(level, str):
            level = getattr(logging, level.upper())
        logger.setLevel(level)
    else:
        logger.setLevel(logging.DEBUG)
    
    if not logger.hasHandlers():
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.DEBUG)

        formatter = Formatter()
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
    
    return logger
