"""
Authentication module for the Jakhade Trading Console.
Simple JSON-file-based user storage with password hashing.
"""

import fcntl
import hashlib
import json
import os
import secrets
import re
import tempfile
import threading
from contextlib import contextmanager
from datetime import datetime
from functools import wraps

from flask import redirect, session, url_for

from paths import data_path, is_production

USERS_FILE = data_path("users.json")
_USERS_LOCK = threading.RLock()
PASSWORD_SCHEME = "scrypt"
SCRYPT_N = 2 ** 14
SCRYPT_R = 8
SCRYPT_P = 1
SCRYPT_DKLEN = 32


def _load_users():
    """Load users from the JSON file."""
    if not os.path.exists(USERS_FILE):
        return {}
    with _USERS_LOCK:
        with open(USERS_FILE, "r") as f:
            return json.load(f)


def _save_users(users):
    """Atomic write: write to tmp then rename. Prevents corruption on crash."""
    with _USERS_LOCK:
        # A per-call temp name: several gunicorn workers may save at once.
        fd, tmp = tempfile.mkstemp(prefix=".users-", suffix=".tmp", dir=os.path.dirname(USERS_FILE))
        try:
            with os.fdopen(fd, "w") as f:
                json.dump(users, f, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, USERS_FILE)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
        try:
            os.chmod(USERS_FILE, 0o600)
        except OSError:
            pass


@contextmanager
def _users_transaction():
    """Load, modify and save users.json as one step across every process.

    The thread lock covers this process; flock on a sidecar file covers the
    other gunicorn workers, so a login in one worker can no longer overwrite a
    password change made in another with a stale copy.
    """
    with _USERS_LOCK:
        os.makedirs(os.path.dirname(USERS_FILE) or ".", exist_ok=True)
        with open(USERS_FILE + ".lock", "a") as lock_file:
            fcntl.flock(lock_file, fcntl.LOCK_EX)
            try:
                users = _load_users()
                yield users
                _save_users(users)
            finally:
                fcntl.flock(lock_file, fcntl.LOCK_UN)


def _public_user(username, data):
    return {
        "username": username,
        "role": data.get("role", "user"),
        "created_at": data.get("created_at"),
        "last_login_at": data.get("last_login_at"),
        "password_changed_at": data.get("password_changed_at"),
    }


def validate_username(username):
    """Return a normalized username suitable for the login namespace."""
    if not isinstance(username, str):
        raise ValueError("Username must be text")
    username = username.strip().lower()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_.-]{2,31}", username):
        raise ValueError("Username must be 3-32 characters: letters, numbers, ., _, or -")
    return username


def _salt_bytes(salt):
    try:
        return bytes.fromhex(salt)
    except (TypeError, ValueError):
        return str(salt).encode("utf-8")


def _scrypt_hash(password, salt_hex):
    salt_bytes = _salt_bytes(salt_hex)
    return hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt_bytes,
        n=SCRYPT_N,
        r=SCRYPT_R,
        p=SCRYPT_P,
        dklen=SCRYPT_DKLEN,
    ).hex()


def _legacy_sha256_hash(password, salt):
    return hashlib.sha256((salt + password).encode("utf-8")).hexdigest()


def hash_password(password, salt=None):
    """
    Hash a password with a salt using SHA-256.

    Args:
        password: The plaintext password.
        salt: Optional hex-encoded salt. Generated if not provided.

    Returns:
        Tuple of (hashed_hex, salt_hex).
    """
    if salt is None:
        salt = secrets.token_hex(16)
    hashed = _scrypt_hash(password, salt)
    return hashed, salt


def verify_password(password, hashed, salt, scheme=None):
    """
    Verify a password against a stored hash and salt.

    Returns:
        True if the password matches, False otherwise.
    """
    if not isinstance(password, str) or not hashed or not salt:
        return False

    algo = scheme or PASSWORD_SCHEME
    if algo == PASSWORD_SCHEME:
        try:
            check = _scrypt_hash(password, salt)
        except (TypeError, ValueError):
            return False
    elif algo == "sha256":
        check = _legacy_sha256_hash(password, salt)
    else:
        return False
    return secrets.compare_digest(check, hashed)


def _user_record(username, password, role):
    username = validate_username(username)
    if role not in ("user", "admin"):
        raise ValueError("Role must be user or admin")
    hashed, salt = hash_password(password)
    now = datetime.now().isoformat()
    return {
        "username": username,
        "hashed_password": hashed,
        "salt": salt,
        "hash_scheme": PASSWORD_SCHEME,
        "role": role,
        "created_at": now,
        "password_changed_at": now,
    }


def _create_first_admin(username, password):
    """Create the admin only if users.json is still empty; False if another process won."""
    record = _user_record(username, password, "admin")
    with _users_transaction() as users:
        if users:
            return False
        users[record["username"]] = record
    return True


def create_user(username, password, role="user"):
    """
    Create a new user and persist to users.json.

    Args:
        username: Unique username string.
        password: Plaintext password (will be hashed).
        role: User role, either 'user' or 'admin'.

    Returns:
        Dict with user info (without password hash).

    Raises:
        ValueError: If the username already exists.
    """
    record = _user_record(username, password, role)
    username = record["username"]
    with _users_transaction() as users:
        if username in users:
            raise ValueError(f"User '{username}' already exists")
        users[username] = record
    return {"username": username, "role": role}


def authenticate(username, password):
    """
    Authenticate a user by username and password.

    Returns:
        User dict (without password hash) on success, None on failure.
    """
    try:
        username = validate_username(username)
    except ValueError:
        return None
    users = _load_users()
    user = users.get(username)
    if user is None:
        return None
    if not verify_password(
        password,
        user.get("hashed_password"),
        user.get("salt"),
        user.get("hash_scheme"),
    ):
        return None
    with _users_transaction() as fresh:
        stored = fresh.get(username)
        if stored is None or stored.get("hashed_password") != user.get("hashed_password"):
            return None  # deleted or password changed while we were verifying
        stored["last_login_at"] = datetime.now().isoformat()
        if stored.get("hash_scheme", PASSWORD_SCHEME) != PASSWORD_SCHEME:
            # Upgrade a legacy sha256 hash now that we know the password. The
            # session version is unchanged: the password itself did not change.
            stored["hashed_password"], stored["salt"] = hash_password(password)
            stored["hash_scheme"] = PASSWORD_SCHEME
        return {"username": stored["username"], "role": stored["role"],
                "session_version": stored.get("session_version", 0)}


def get_user(username):
    """
    Look up a user by username.

    Returns:
        User dict (without password hash) or None.
    """
    try:
        username = validate_username(username)
    except ValueError:
        return None
    users = _load_users()
    user = users.get(username)
    if user is None:
        return None
    return {"username": user["username"], "role": user["role"],
            "session_version": user.get("session_version", 0)}


def list_users():
    """Return public user records without password material."""
    users = _load_users()
    return [_public_user(key, value) for key, value in sorted(users.items())]


def update_user_password(username, password):
    """Set a user's password hash and metadata. Returns public user or None."""
    username = validate_username(username)
    hashed, salt = hash_password(password)
    with _users_transaction() as users:
        if username not in users:
            return None
        users[username].update(
            hashed_password=hashed,
            salt=salt,
            hash_scheme=PASSWORD_SCHEME,
            password_changed_at=datetime.now().isoformat(),
            # Sessions carry the version they were issued under; bumping it signs
            # out every existing session of this account.
            session_version=users[username].get("session_version", 0) + 1,
        )
        return _public_user(username, users[username])


def start_session(user):
    """Fill a fresh session for an authenticated user."""
    session.clear()
    session["user"] = user["username"]
    session["role"] = user.get("role", "user")
    session["sv"] = user.get("session_version", 0)
    session.permanent = True


def current_user():
    """The signed-in user if the session is still valid, else None.

    A session stops being valid when its account is deleted or its password
    changes (see update_user_password).
    """
    username = session.get("user")
    user = get_user(username) if username else None
    if user is None or session.get("sv", 0) != user.get("session_version", 0):
        return None
    return user


def require_auth(f):
    """Flask route decorator that requires an authenticated session."""

    @wraps(f)
    def decorated(*args, **kwargs):
        if current_user() is None:
            session.clear()
            return redirect(url_for("login"))
        return f(*args, **kwargs)

    return decorated


def require_admin(f):
    """Flask route decorator that requires an admin session.

    The role comes from current user storage, not the session, so a demoted
    account loses admin pages immediately.
    """

    @wraps(f)
    def decorated(*args, **kwargs):
        user = current_user()
        if user is None or user.get("role") != "admin":
            return redirect(url_for("login"))
        return f(*args, **kwargs)

    return decorated


def require_admin_strict(f):
    """Require an authenticated admin confirmed from current user storage."""
    @wraps(f)
    def decorated(*args, **kwargs):
        user = current_user()
        if not user:
            return redirect(url_for("login"))
        if user.get("role") != "admin":
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return decorated


def ensure_default_admin():
    """Bootstrap the first admin from env vars.

    In production (any FLASK_ENV other than development/testing) an admin is
    created only from DEFAULT_ADMIN_PASSWORD. In development a random password
    is generated when none is set. The password itself is never printed.
    """
    users = _load_users()
    if users:
        return
    uname = os.environ.get("DEFAULT_ADMIN_USERNAME", "admin")
    pw = os.environ.get("DEFAULT_ADMIN_PASSWORD", "")
    if is_production():
        if not pw:
            print("WARNING: No users exist and DEFAULT_ADMIN_PASSWORD not set. "
                  "Create an admin via: python -c \"from auth import create_user; "
                  "create_user('admin','YourStrongPassword','admin')\"", flush=True)
            return
        if _create_first_admin(uname, pw):
            print(f"Admin '{uname}' created from env (first-run bootstrap).", flush=True)
        return
    generated = not pw
    if generated:
        pw = secrets.token_urlsafe(12) + "aA1!"
    # Several gunicorn workers import auth at once; only the one that creates
    # the admin may write the hint, or another worker's password would win.
    if not _create_first_admin(uname, pw):
        return
    if generated:
        hint_path = data_path(".dev_admin_password")
        fd = os.open(hint_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(pw + "\n")
        print(f"DEV: admin '{uname}' created with a random password, saved to {hint_path}.", flush=True)
    else:
        print(f"DEV: admin '{uname}' created from DEFAULT_ADMIN_PASSWORD.", flush=True)


# Auto-create admin on import if no users exist.
ensure_default_admin()
