"""No network from the acceptance harness tests: a stray call fails the test
instead of spending money. Loopback stays open (the tests run local servers)."""
import pytest


@pytest.fixture(autouse=True)
def _harness_tests_have_no_network(request):
    if not request.module.__name__.startswith("test_acceptance"):
        yield
        return
    from offline import offline_sockets
    with offline_sockets():
        yield
