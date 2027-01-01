"""
Where runtime state lives.

Databases, account and engine state files, caches, backups and logs are kept
in one data directory. It defaults to the code directory, which is how the
console has always run locally. Set JTC_DATA_DIR to move all of it elsewhere,
for example onto a volume when the code directory is read-only (Docker,
systemd with ProtectSystem=strict); the directory is created if missing.
"""

import os

CODE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load .env before anything reads the environment. Every module that needs a
# setting imports this one (directly or through config) first, while the
# launchers load .env only after their imports. Real environment variables win.
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(CODE_DIR, ".env"))
except ImportError:
    pass

DATA_DIR = os.path.abspath(os.path.expanduser(os.environ.get("JTC_DATA_DIR") or CODE_DIR))

if DATA_DIR != CODE_DIR:
    os.makedirs(DATA_DIR, exist_ok=True)


def data_path(*parts: str) -> str:
    """Absolute path of a runtime file or directory inside the data directory."""
    return os.path.join(DATA_DIR, *parts)


# FLASK_ENV values that relax production safeguards. Anything else, including a
# typo or an unset variable, is treated as production so the defaults fail closed.
NON_PRODUCTION_ENVS = ("development", "testing")


def is_production() -> bool:
    return os.environ.get("FLASK_ENV", "production").strip().lower() not in NON_PRODUCTION_ENVS
