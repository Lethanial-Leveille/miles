"""The temporary second instance. Started by acceptance/runner.py, never by hand.

Order matters and is the whole safety argument:

  1. Check that the Anthropic settings are the harness's: a dummy key and a base
     URL on loopback, the metering proxy. This process never holds a real key.
  2. Install the network and subprocess guards BEFORE importing the app, so even
     an import time call cannot get out.
  3. Import the app. MILES_DB_PATH points at the copy, and the instance refuses
     to go on if the app resolved any other path.
  4. Install the provider stubs, run the self test, then serve on 127.0.0.1.

It adds one route group, /_accept, that exists only in this process and needs a
random token. /_accept/voice_turn is the voice path: the same ask_nova call the
voice loop makes, entered where speech recognition hands off its text.
"""
import hmac
import os
import secrets
import sys
from pathlib import Path

import re

DUMMY_SHAPE = re.compile(r"sk-ant-harness-[0-9a-f]{64}")   # the same shape as acceptance/meter.py TOKEN_SHAPE


def voice_flags(followup):
    """How voice_main opens a turn: by name first, then in the follow up window."""
    return {"named": not followup, "followup": bool(followup)}


def main():
    root = Path(os.environ["ACCEPT_ROOT"])
    expected_db = os.environ["MILES_DB_PATH"]
    live_db = os.environ["ACCEPT_LIVE_DB"]
    port = int(os.environ["ACCEPT_PORT"])
    token = Path(os.environ["ACCEPT_TOKEN_FILE"]).read_text().strip()
    if os.path.realpath(expected_db) == os.path.realpath(live_db):
        sys.exit("refusing to start: the database path is the live one")

    base_url = os.environ.get("ANTHROPIC_BASE_URL", "")
    if not base_url.startswith("http://127.0.0.1:") or not DUMMY_SHAPE.fullmatch(os.environ.get("ANTHROPIC_API_KEY", "")):
        sys.exit("refusing to start: the model calls must go through the metering proxy")
    os.environ["MILES_JWT_SECRET"] = secrets.token_hex(32)
    os.environ.setdefault("MILES_PASSWORD_HASH", "unused-in-acceptance-runs")

    sys.path.insert(0, str(root / "acceptance_pkg"))
    sys.path.insert(0, str(root / "src"))
    from acceptance import guards

    outbox = guards.Outbox()
    usage = guards.Usage()
    guards.install_network_guard(outbox)
    guards.install_subprocess_guard(outbox)

    import server
    from auth import create_token
    import brain
    from fastapi import APIRouter, Depends, Header, HTTPException
    from pydantic import BaseModel

    guards.install_stubs(outbox)
    guards.install_usage_counter(usage)
    checks = guards.self_test(outbox, expected_db, live_db)

    def need_token(x_accept_token: str = Header(default="")):
        if not hmac.compare_digest(x_accept_token, token):
            raise HTTPException(status_code=404)

    router = APIRouter(prefix="/_accept", dependencies=[Depends(need_token)])

    class VoiceTurn(BaseModel):
        message: str
        followup: bool = False

    @router.get("/health")
    def health():
        return {"ok": all(checks.values()), "checks": checks}

    @router.get("/token")
    def text_token():
        return {"token": create_token("acceptance")}

    @router.get("/agent_token")
    def agent_token():
        # The Mac's token, for scenarios that call the agent routes. Scoped like
        # the real one, so a route that must refuse it still does.
        from auth import AGENT_SCOPE
        return {"token": create_token("acceptance", expires_minutes=60, scope=AGENT_SCOPE)}

    @router.post("/voice_turn")
    def voice_turn(body: VoiceTurn):
        # The same call voice_main makes: device and channel are the defaults
        # (pi, voice), so the reply goes through the speech consumer, which is
        # stubbed to record what would have been spoken.
        # The first turn is opened with the wake word, as in voice_main
        # (named=True), and a later one is heard in the follow up window. With
        # neither, the model saw a message marked as nothing and could take an
        # ordinary request for room talk and call ignore, which answers nothing.
        result = brain.ask_nova(body.message, **voice_flags(body.followup))
        return {"text": result.text}

    @router.get("/warm")
    def warm():
        # Whether the embedding model is in memory, so a scenario that times its
        # first turn can wait for the server's startup warm-up like a real restart
        # does. A commit without the warm-up never answers true.
        import embeddings
        return {"warm": bool(getattr(embeddings, "is_loaded", lambda: False)())}

    @router.get("/read_tools")
    def read_tools():
        # The tools at the READ tier. Every other tool changes something.
        from tools import Permission
        reg = brain.registry
        return {"read": sorted(n for n in reg.names() if reg.get(n).permission is Permission.READ)}

    @router.post("/drain")
    def drain():
        items, spoken = outbox.drain()
        return {"outbox": items, "spoken": spoken, "usage": usage.drain()}

    server.app.include_router(router)

    import uvicorn
    # The plain asyncio loop and h11, never uvloop or httptools: libuv does its
    # own lookups and connects, which the socket guards cannot see.
    uvicorn.run(server.app, host="127.0.0.1", port=port, log_level="warning",
                loop="asyncio", http="h11")


if __name__ == "__main__":
    main()
