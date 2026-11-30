"""The whole environment of the temporary instance, and of the copy migration.

It starts empty and gets only the names below, so no real key, token or
setting of the person running it can reach the app. HOME and the working
directory are inside the run's temp folder, so no .env can be found by
searching parent folders. A setting the app needs that is not listed is added
here, by name, with a fake or stub value, never copied from the real
environment (only LANG, TZ, PATH and PYTHONUSERBASE are).
"""
import os
import re
import site
from pathlib import Path

from .meter import TOKEN_SHAPE

ALLOWED_NAMES = frozenset({
    "PATH", "LANG", "TZ", "PYTHONUSERBASE", "HOME",
    "PYTHONDONTWRITEBYTECODE", "PYTHONPATH",
    "ACCEPT_ROOT", "ACCEPT_PORT", "ACCEPT_LIVE_DB", "ACCEPT_TOKEN_FILE",
    "MILES_DB_PATH",
    "ANTHROPIC_BASE_URL", "ANTHROPIC_API_KEY",
    "HF_HOME", "HF_HUB_OFFLINE",
})
# Names that look secret but hold a path to a random value the harness made, or
# the dummy key. Anything else matching the pattern must not reach the instance.
SECRET_NAME = re.compile(r"KEY|TOKEN|SECRET|PASSWORD", re.I)
PATH_ONLY = frozenset({"ACCEPT_TOKEN_FILE"})


class EnvError(Exception):
    pass


def check(env):
    """Raise unless the environment is only the allowlist and holds no real secret."""
    extra = set(env) - ALLOWED_NAMES
    if extra:
        raise EnvError(f"not on the allowlist: {sorted(extra)}")
    for name, value in env.items():
        if SECRET_NAME.search(name) and name not in PATH_ONLY and not (
                name == "ANTHROPIC_API_KEY" and TOKEN_SHAPE.fullmatch(value)):
            raise EnvError(f"{name} looks secret and is not the run's dummy key")   # never the value
    return env


def _base(root):
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(Path(root) / "home"),
        "PYTHONUSERBASE": os.environ.get("PYTHONUSERBASE") or site.getuserbase(),
        "PYTHONDONTWRITEBYTECODE": "1",
        # src/embeddings.py:get_model() loads the sentence-transformers model on the
        # first memory lookup. HOME is redirected, so without these the model would
        # not be found and the app would try huggingface.co. Read the Pi's own
        # cache, and never go to the network.
        "HF_HOME": os.path.join(os.path.expanduser("~"), ".cache", "huggingface"),
        "HF_HUB_OFFLINE": "1",
    }
    for name in ("LANG", "TZ"):
        if os.environ.get(name):
            env[name] = os.environ[name]
    return env


def instance_env(root, port, live_db, token_path, case_db, proxy_url, api_key):
    """`api_key` is the run's random dummy key (meter.new_token()), never a real one."""
    env = _base(root)
    env.update({
        "PYTHONPATH": str(Path(root) / "code" / "acceptance_pkg"),
        "ACCEPT_ROOT": str(Path(root) / "code"),
        "ACCEPT_PORT": str(port),
        "ACCEPT_LIVE_DB": str(live_db),
        "ACCEPT_TOKEN_FILE": str(token_path),
        "MILES_DB_PATH": str(case_db),
        "ANTHROPIC_BASE_URL": proxy_url,
        "ANTHROPIC_API_KEY": api_key,
    })
    return check(env)


def migration_env(root, case_db):
    """The same empty, allowlisted environment, with MILES_DB_PATH on the copy."""
    env = _base(root)
    env.update({"PYTHONPATH": str(Path(root) / "code" / "src"), "MILES_DB_PATH": str(case_db)})
    return check(env)
