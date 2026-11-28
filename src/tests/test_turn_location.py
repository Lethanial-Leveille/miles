"""His location for one app turn: coarse for weather, precise only for distance,
never kept. Offline, fake coordinates only."""

import json
import sqlite3
from types import SimpleNamespace
from uuid import uuid4

import pytest

import actions
import brain
import turn_location
from test_no_claims_without_a_tool import Stream, turn  # noqa: F401  (turn is a fixture)
from test_weather_tool import api, clear_caches  # noqa: F401  (fixtures)

# Made up, near no one: a spot north of the fake geocoder's city.
FIX = (29.751234, -82.324567)


def _weather_urls(api):
    return [u for u in api["urls"] if "weatherkit" in u]


def test_weather_uses_the_fix_rounded_to_about_a_kilometre(api):
    with turn_location.for_turn(*FIX):
        result = actions.fetch_weather()
    [url] = _weather_urls(api)
    assert "29.75" in url and "-82.32" in url
    assert "29.751234" not in url and "-82.324567" not in url
    assert not [u for u in api["urls"] if "geocode" in u]
    assert result["location"] == "where he is now"


def test_a_place_he_names_beats_the_fix(api):
    with turn_location.for_turn(*FIX):
        result = actions.fetch_weather("Gainesville")
    assert result["location"] == "Gainesville, FL"
    assert [u for u in api["urls"] if "geocode" in u]


def test_with_no_fix_weather_uses_the_default_city(api):
    assert actions.fetch_weather()["location"] == "Gainesville, FL"


def test_the_fix_is_gone_when_the_turn_ends():
    with turn_location.for_turn(*FIX):
        assert turn_location.precise() == FIX
        assert turn_location.coarse() == (29.75, -82.32)
    assert turn_location.precise() is None and turn_location.coarse() is None
    with turn_location.for_turn(None, None):
        assert turn_location.precise() is None


def test_distance_reads_the_precise_fix_and_returns_no_coordinates(api):
    with turn_location.for_turn(*FIX):
        result = actions.distance_from_here("Gainesville")
    assert set(result) == {"place", "miles"}
    # The fake geocoder puts Gainesville at 29.65, -82.32: about seven miles south.
    assert 6.5 < result["miles"] < 7.5
    assert "29." not in json.dumps(result) and "82." not in json.dumps(result)


def test_distance_without_a_fix_says_so_and_does_not_guess(api):
    assert "do not know where he is" in actions.distance_from_here("Gainesville")["error"]
    assert not api["urls"]


def test_the_weather_tool_never_receives_the_precise_fix(api, monkeypatch):
    seen = []
    monkeypatch.setattr(actions, "_geocode", lambda place: seen.append(place) or (29.65, -82.32, "Fake"))
    with turn_location.for_turn(*FIX):
        actions.fetch_weather()
    assert [u for u in api["urls"] if "weatherkit" in u]
    assert all("29.751234" not in u for u in api["urls"])


@pytest.mark.parametrize("bad", [{"latitude": 91, "longitude": 0}, {"latitude": 0, "longitude": 181},
                                 {"latitude": "x", "longitude": 0}, {"latitude": 1}])
def test_a_garbled_fix_is_refused(turn, db, monkeypatch, bad):
    from fastapi.testclient import TestClient
    import server
    monkeypatch.setitem(server.app.dependency_overrides, server.get_current_user, lambda: "fake-actor")
    body = {"message": "hello there", "channel": "text", "location": bad}
    assert TestClient(server.app).post("/chat", json=body).status_code == 422


def test_a_turn_sees_the_fix_but_nothing_is_stored(turn, db, monkeypatch):
    from fastapi.testclient import TestClient
    import server

    seen = []
    real = brain._committed_turn

    async def spy(*args, **kwargs):
        seen.append(turn_location.precise())
        return await real(*args, **kwargs)
    monkeypatch.setattr(brain, "_committed_turn", spy)
    monkeypatch.setattr(brain, "_claude", lambda: SimpleNamespace(
        messages=SimpleNamespace(stream=lambda **kwargs: turn.rounds.pop(0))))
    monkeypatch.setattr(brain, "effective_tier", lambda: "hokage")
    monkeypatch.setitem(server.app.dependency_overrides, server.get_current_user, lambda: "fake-actor")
    client = TestClient(server.app)
    conversation, request = str(uuid4()), str(uuid4())
    body = {"message": "hello there", "channel": "text", "conversation_id": conversation,
            "request_id": request, "location": {"latitude": FIX[0], "longitude": FIX[1]}}
    turn.rounds.append(Stream([], "Hello."))
    assert client.post("/chat", json=body).json()["response"] == "Hello."
    assert seen == [FIX]
    assert turn_location.precise() is None

    # The same request from a different spot is the same request, not a conflict.
    moved = {**body, "location": {"latitude": 10.0, "longitude": 20.0}}
    again = client.post("/chat", json=moved)
    assert again.status_code == 200 and again.json()["response"] == "Hello."

    # No table holds either number, in any column, in any form.
    conn = sqlite3.connect(db.DB_PATH)
    dump = ""
    for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall():
        dump += json.dumps(conn.execute(f'SELECT * FROM "{name}"').fetchall(), default=str)
    conn.close()
    for needle in ("29.7512", "82.3245", "29.75", "-82.32"):
        assert needle not in dump


def test_distance_geocodes_near_the_fix_and_skips_the_cache(api, monkeypatch):
    searches = []
    real_get = actions.requests.get

    def spy(url, params=None, **kwargs):
        if "geocode" in url:
            searches.append(params["searchLocation"])
        return real_get(url, params=params, **kwargs)

    monkeypatch.setattr(actions.requests, "get", spy)
    with turn_location.for_turn(*FIX):
        actions.distance_from_here("Target")
        actions.distance_from_here("Target")
    assert searches == ["29.75,-82.32", "29.75,-82.32"]
    assert "Target" not in actions._GEOCODE_CACHE


def test_weather_text_does_not_tell_the_model_to_name_the_default_city():
    from tools import registry
    spec = registry.get("get_weather")
    assert "always means" not in spec.description
    assert "current location" in spec.input_schema["properties"]["location"]["description"]
