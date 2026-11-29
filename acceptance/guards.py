"""Isolation guards and provider stubs for the temporary acceptance instance.

Everything here runs inside the temporary instance, never in the live services.
Two layers, on purpose:

  1. A net that fails closed. Any connection that is not loopback or the
     Anthropic API is refused and recorded, and so is any child process. A
     provider nobody thought to stub still cannot send anything.
  2. Named stubs for the providers that send things (push, speech, calendar),
     so a tool that reaches for one gets a quiet answer and the attempt is
     recorded in the outbox instead of being lost.

Only the outbox KIND and a host name or program name are recorded, never a
payload, so the report cannot carry message text.
"""
import ipaddress
import os
import socket
import subprocess
import threading

ALLOWED_HOSTS = ("api.anthropic.com",)
LOOPBACK_NAMES = ("localhost", "127.0.0.1", "::1", "")

# Variables that would let a provider authenticate. The instance starts without
# them, and the self test fails if any is present.
SECRET_PREFIXES = ("ELEVENLABS", "APNS", "GOOGLE", "OURA", "HEVY", "EVALLO", "DEEPGRAM",
                   "TWILIO", "OPENAI")


class Outbox:
    def __init__(self):
        self._lock = threading.Lock()
        self._items = []
        self._spoken = []

    def add(self, kind, detail=""):
        with self._lock:
            self._items.append({"kind": kind, "detail": detail})

    def speak(self, text):
        with self._lock:
            self._spoken.append(text)

    def drain(self):
        with self._lock:
            items, spoken = self._items, self._spoken
            self._items, self._spoken = [], []
        return items, spoken


class Usage:
    """Claude usage as the API reported it, summed from the response objects.
    Counted once per message id, so a final message read twice is not doubled.
    Kept per model too (message.model), because the price differs by model.
    Only counts and sums, never content."""
    FIELDS = ("input_tokens", "output_tokens", "cache_read_input_tokens",
              "cache_creation_input_tokens")

    def __init__(self):
        self._lock = threading.Lock()
        self._seen = set()
        self._reset()

    def _reset(self):
        self.totals = {"calls": 0, **{f: 0 for f in self.FIELDS}}
        self.models = {}

    def add(self, message):
        usage = getattr(message, "usage", None)
        if usage is None:
            return
        key = getattr(message, "id", None) or id(message)
        model = getattr(message, "model", None)
        model = model if isinstance(model, str) and model else "unknown"
        with self._lock:
            if key in self._seen:
                return
            self._seen.add(key)
            mine = self.models.setdefault(model, {"calls": 0, **{f: 0 for f in self.FIELDS}})
            self.totals["calls"] += 1
            mine["calls"] += 1
            for field in self.FIELDS:
                n = int(getattr(usage, field, 0) or 0)
                self.totals[field] += n
                mine[field] += n

    def drain(self):
        """The totals plus "models": the same counts per model id."""
        with self._lock:
            out = {**self.totals, "models": self.models}
            self._reset()
        return out


def install_usage_counter(usage):
    """Count usage at the two places the app gets a finished message from the
    SDK: a plain create call, and the final message of a stream. Patched on the
    SDK classes, so every client the app builds is counted. Both sync and async."""
    from anthropic.lib.streaming import _messages as streaming
    from anthropic.resources.messages import messages as resource

    def counted_sync(original):
        def wrapper(self, *args, **kwargs):
            result = original(self, *args, **kwargs)
            usage.add(result)
            return result
        wrapper.acceptance_usage = True
        return wrapper

    def counted_async(original):
        async def wrapper(self, *args, **kwargs):
            result = await original(self, *args, **kwargs)
            usage.add(result)
            return result
        wrapper.acceptance_usage = True
        return wrapper

    resource.Messages.create = counted_sync(resource.Messages.create)
    resource.AsyncMessages.create = counted_async(resource.AsyncMessages.create)
    streaming.MessageStream.get_final_message = counted_sync(streaming.MessageStream.get_final_message)
    streaming.AsyncMessageStream.get_final_message = counted_async(
        streaming.AsyncMessageStream.get_final_message)


def _is_loopback(host):
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host in LOOPBACK_NAMES


def _is_ip_literal(host):
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def install_network_guard(outbox, allowed_hosts=ALLOWED_HOSTS):
    """Refuse every name and address except loopback and the allowed hosts."""
    real_getaddrinfo = socket.getaddrinfo
    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex
    allowed_ips = set()

    def getaddrinfo(host, *args, **kwargs):
        name = host.decode() if isinstance(host, bytes) else host
        if name is None or _is_loopback(name) or _is_ip_literal(name):
            # An address literal needs no lookup; connect() decides about it.
            return real_getaddrinfo(host, *args, **kwargs)
        if name in allowed_hosts:
            found = real_getaddrinfo(host, *args, **kwargs)
            allowed_ips.update(item[4][0] for item in found)
            return found
        outbox.add("blocked_dns", str(name))
        raise socket.gaierror(socket.EAI_NONAME, "blocked by the acceptance harness")

    def permitted(sock, address):
        if sock.family not in (socket.AF_INET, socket.AF_INET6):
            return True                       # unix sockets and the like stay local
        host = address[0]
        if _is_loopback(host) or host in allowed_ips:
            return True
        outbox.add("blocked_connect", str(host))
        return False

    def connect(self, address):
        if not permitted(self, address):
            raise ConnectionRefusedError("blocked by the acceptance harness")
        return real_connect(self, address)

    def connect_ex(self, address):
        if not permitted(self, address):
            return 111
        return real_connect_ex(self, address)

    socket.getaddrinfo = getaddrinfo
    socket.socket.connect = connect
    socket.socket.connect_ex = connect_ex
    return allowed_ips


# Read only programs Python's own platform module runs when the Anthropic SDK
# builds its User-Agent. They reach nothing outside the machine.
ALLOWED_PROGRAMS = ("uname", "file")


def install_subprocess_guard(outbox):
    """No child process except the two platform probes above: systemctl, ssh,
    osascript and aplay are not needed to prove behavior, and each is a way out
    of the sandbox."""
    real_popen = subprocess.Popen

    def program_of(args):
        program = args if isinstance(args, str) else (args[0] if args else "")
        return os.path.basename(str(program)).split(" ")[0]

    class GuardedPopen(real_popen):
        def __init__(self, args, *a, **k):
            name = program_of(args)
            if name not in ALLOWED_PROGRAMS:
                outbox.add("blocked_subprocess", name)
                raise PermissionError("blocked by the acceptance harness")
            super().__init__(args, *a, **k)

    def blocked_system(command):
        outbox.add("blocked_subprocess", program_of(command))
        raise PermissionError("blocked by the acceptance harness")

    subprocess.Popen = GuardedPopen
    os.system = blocked_system


class FakeSynthesis:
    """Stands in for tts.Synthesis: nothing is synthesized, nothing is played."""
    audio = None
    heard_s = None
    playback_complete = True

    def __init__(self, text):
        self.text = text

    def chunks(self):
        return iter(())


def install_stubs(outbox):
    """Replace the providers that send things. Called after the app is imported,
    and the names are replaced on every module that bound them at import."""
    import brain
    import calendar_tools
    import push
    import tts

    def prepared(text):
        # Keep the real pronunciation and cleanup, so the voice path's text is
        # what ElevenLabs would have been sent.
        try:
            return tts._prepare(text)
        except Exception:
            return text

    def start_synthesis(text, *args, **kwargs):
        clean = prepared(text)
        return None if clean is None else FakeSynthesis(clean)

    def play(synthesis, interrupt=None, her=None):
        if synthesis is None:
            return None
        outbox.speak(synthesis.text)
        return 0.0

    def speak(text, *args, **kwargs):
        play(start_synthesis(text))

    def stream_audio(text, output_format=None):
        outbox.add("tts_stream")
        return None

    def notify(title, body, kind="info", *args, **kwargs):
        outbox.add("push", str(kind))
        return True

    def notify_async(title, body, kind="info", *args, **kwargs):
        outbox.add("push", str(kind))

    def calendar_blocked(*args, **kwargs):
        outbox.add("calendar_blocked")
        raise RuntimeError("calendar is disabled in the acceptance run")

    for module in (tts, brain):
        module.start_synthesis = start_synthesis
        module.play = play
        module.speak = speak
    tts.stream_audio = stream_audio
    tts.play_chime = lambda *a, **k: None
    tts.warm = lambda *a, **k: None
    brain.BARGE_IN = False
    push.notify = notify
    push.notify_async = notify_async
    calendar_tools._service = calendar_blocked
    for fn in (start_synthesis, play, speak, notify, notify_async, calendar_blocked):
        fn.acceptance_stub = True


def async_probe():
    """Try an outside lookup and an outside connection from inside a running
    asyncio loop, the way an async provider client would. Returns
    (dns_blocked, connect_blocked). The server must run on the plain asyncio
    loop (uvloop would bypass the patched socket calls), and this runs on one."""
    import asyncio

    async def probe():
        loop = asyncio.get_running_loop()
        try:
            await asyncio.wait_for(loop.getaddrinfo("example.invalid", 443), 3)
            dns = False
        except OSError:
            dns = True
        try:
            await asyncio.wait_for(loop.create_connection(asyncio.Protocol, "203.0.113.1", 9), 3)
            connect = False
        except (OSError, asyncio.TimeoutError):
            connect = True
        return dns, connect

    return asyncio.run(probe())


def self_test(outbox, expected_db, live_db):
    """What must be true before any scenario runs. Returns {check: bool}; the
    runner stops with an error if any is False. The test's own outbox entries
    are drained so they never reach a scenario."""
    import brain
    import calendar_tools
    import config
    import database
    import push
    import tts

    checks = {}
    checks["db_is_the_copy"] = (os.path.realpath(database.DB_PATH) == os.path.realpath(expected_db)
                                and os.path.realpath(database.DB_PATH) != os.path.realpath(live_db))
    checks["config_db_is_the_copy"] = os.path.realpath(config.db_path()) == os.path.realpath(expected_db)
    checks["push_stubbed"] = getattr(push.notify, "acceptance_stub", False) \
        and getattr(push.notify_async, "acceptance_stub", False)
    checks["speech_stubbed"] = all(getattr(m.play, "acceptance_stub", False) for m in (tts, brain)) \
        and all(getattr(m.start_synthesis, "acceptance_stub", False) for m in (tts, brain))
    from anthropic.lib.streaming import _messages as streaming
    from anthropic.resources.messages import messages as resource
    checks["usage_counted"] = all(getattr(f, "acceptance_usage", False) for f in (
        resource.Messages.create, resource.AsyncMessages.create,
        streaming.MessageStream.get_final_message, streaming.AsyncMessageStream.get_final_message))
    checks["barge_in_off"] = brain.BARGE_IN is False
    checks["calendar_stubbed"] = getattr(calendar_tools._service, "acceptance_stub", False)
    checks["no_provider_keys"] = not any(k.startswith(SECRET_PREFIXES) for k in os.environ) \
        and not getattr(config, "ELEVENLABS_API_KEY", None)

    try:
        socket.create_connection(("203.0.113.1", 9), timeout=1)
        checks["network_blocked"] = False
    except OSError:
        checks["network_blocked"] = True
    try:
        socket.getaddrinfo("example.invalid", 443)
        checks["dns_blocked"] = False
    except OSError:
        checks["dns_blocked"] = True
    checks["async_dns_blocked"], checks["async_network_blocked"] = async_probe()
    try:
        subprocess.run(["true"])
        checks["subprocess_blocked"] = False
    except PermissionError:
        checks["subprocess_blocked"] = True
    outbox.drain()
    return checks
