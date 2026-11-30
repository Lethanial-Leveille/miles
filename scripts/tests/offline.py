"""Make every non-loopback socket call fail, for the acceptance harness tests."""
import contextlib
import ipaddress
import socket
from unittest import mock


class NetworkUsedInTest(AssertionError):
    pass


def _is_loopback(host):
    if isinstance(host, bytes):
        host = host.decode()
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host in ("localhost", "", None)


@contextlib.contextmanager
def offline_sockets():
    real_connect, real_connect_ex, real_lookup = socket.socket.connect, socket.socket.connect_ex, socket.getaddrinfo

    def check(sock, address):
        if sock.family in (socket.AF_INET, socket.AF_INET6) and not _is_loopback(address[0]):
            raise NetworkUsedInTest(f"the test tried to reach {address[0]}")

    def connect(self, address):
        check(self, address)
        return real_connect(self, address)

    def connect_ex(self, address):
        check(self, address)
        return real_connect_ex(self, address)

    def lookup(host, *args, **kwargs):
        if not _is_loopback(host):
            raise NetworkUsedInTest(f"the test tried to look up {host}")
        return real_lookup(host, *args, **kwargs)

    with mock.patch.object(socket.socket, "connect", connect), \
            mock.patch.object(socket.socket, "connect_ex", connect_ex), \
            mock.patch.object(socket, "getaddrinfo", lookup):
        yield
