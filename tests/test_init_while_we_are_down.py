"""``decimalai.init()`` while DecimalAI doesn't answer: the program starts, and says so once.

Up to 0.31 nothing listening at the address stopped the program with ``DecimalConfigError``. So while we
were down, a customer's agent that restarted stayed down with us.
"""

from __future__ import annotations

import io
import logging
import urllib.error
import urllib.request

import pytest

import decimalai
from decimalai._config import DecimalConfigError

NOWHERE = "http://127.0.0.1:9"


@pytest.fixture
def asked(monkeypatch):
    """The start-up requests, answered as each test says."""
    monkeypatch.delenv("DECIMALAI_SKIP_VERIFY", raising=False)
    urls = []

    def answer(with_):
        def urlopen(request, timeout=None):
            urls.append(request.full_url)
            raise with_
        monkeypatch.setattr(urllib.request, "urlopen", urlopen)
        return urls

    return answer


@pytest.mark.parametrize("why", [
    urllib.error.URLError(ConnectionRefusedError(61, "Connection refused")),
    urllib.error.URLError(OSError(8, "nodename nor servname provided, or not known")),
    urllib.error.URLError(TimeoutError("timed out")),
    TimeoutError("timed out"),
], ids=["refused", "no such name", "slow to connect", "slow to answer"])
def test_the_program_starts(asked, caplog, why):
    urls = asked(why)
    with caplog.at_level(logging.WARNING, logger="decimalai"):
        decimalai.init(api_key="dai_sk_test", base_url=NOWHERE, agent_name="support")
    [said] = [record.getMessage() for record in caplog.records if "decimalai.init" in record.getMessage()]
    assert NOWHERE in said
    assert len(urls) == 1, "a server that didn't answer is not asked a second time at start-up"
    assert decimalai._config._get_config().base_url == NOWHERE


def test_the_warning_says_what_happens_to_the_runs(asked, caplog):
    asked(urllib.error.URLError(ConnectionRefusedError(61, "Connection refused")))
    with caplog.at_level(logging.WARNING, logger="decimalai"):
        decimalai.init(api_key="dai_sk_test", base_url=NOWHERE)
    [said] = [record.getMessage() for record in caplog.records if "decimalai.init" in record.getMessage()]
    assert "Connection refused" in said and "Your program goes on" in said and "is lost" in said
    assert "DECIMAL_BASE_URL" in said


@pytest.mark.parametrize("status", [401, 403])
def test_a_key_that_is_refused_still_stops_it(asked, status):
    asked(urllib.error.HTTPError(NOWHERE, status, "no", {}, io.BytesIO(b"{}")))
    with pytest.raises(DecimalConfigError):
        decimalai.init(api_key="dai_sk_test", base_url=NOWHERE)
