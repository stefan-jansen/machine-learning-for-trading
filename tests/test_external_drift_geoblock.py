"""The Polymarket drift smoke skips a confirmed geographic block and nothing else.

The weekly job cannot produce a block or a retired endpoint on demand, so the HTTP
responses are replaced here and the real provider raises its own errors from them.
"""

from __future__ import annotations

import httpx
import pytest

from tests.test_external_drift import test_prediction_markets_polymarket_reachable as smoke

_MARKET = {
    "slug": "an-old-market",
    "startDate": "2020-01-01T00:00:00Z",
    "clobTokenIds": '["11111111111111111111", "22222222222222222222"]',
}


def _serve(monkeypatch, *, history: int, geoblock: int, blocked: bool) -> None:
    def send(client, request, **kwargs):
        path = request.url.path
        if path == "/api/geoblock":
            return httpx.Response(geoblock, json={"blocked": blocked}, request=request)
        if path == "/markets":
            return httpx.Response(200, json=[_MARKET], request=request)
        if path.startswith("/markets/slug/"):
            return httpx.Response(200, json=_MARKET, request=request)
        return httpx.Response(history, text="refused", request=request)

    monkeypatch.setattr(httpx.Client, "send", send)


@pytest.mark.parametrize("status", [403, 451])
def test_refusal_confirmed_by_the_geoblock_endpoint_skips(monkeypatch, status):
    _serve(monkeypatch, history=status, geoblock=200, blocked=True)
    with pytest.raises(pytest.skip.Exception):
        smoke()


@pytest.mark.parametrize(
    ("history", "geoblock", "blocked"),
    [
        pytest.param(410, 200, True, id="retired-endpoint-from-a-blocked-region"),
        pytest.param(403, 200, False, id="refused-where-nothing-is-blocked"),
        pytest.param(403, 503, True, id="block-cannot-be-confirmed"),
    ],
)
def test_other_failures_fail(monkeypatch, history, geoblock, blocked):
    _serve(monkeypatch, history=history, geoblock=geoblock, blocked=blocked)
    # A skip is caught too: left to propagate, it would report this test as skipped.
    with pytest.raises((Exception, pytest.skip.Exception), match=f"HTTP {history}") as raised:
        smoke()
    assert not isinstance(raised.value, pytest.skip.Exception), "skipped instead of failing"
