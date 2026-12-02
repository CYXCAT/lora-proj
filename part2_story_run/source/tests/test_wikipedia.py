"""Offline coverage of Wikimedia errors, retry, and the two-stage search."""
import requests
import pytest

from agentflow import tools


class Response:
    def __init__(self, status=200, data=None, text='', headers=None):
        self.status_code = status
        self.ok = status < 400
        self.data = data
        self.text = text
        self.headers = headers or {'Content-Type': 'application/json'}

    def json(self):
        if isinstance(self.data, Exception):
            raise self.data
        return self.data


@pytest.fixture(autouse=True)
def config(monkeypatch):
    monkeypatch.setenv('WIKI_USER_AGENT', 'ExampleProject/1.0 (https://example.org/project)')
    monkeypatch.setenv('WIKI_MIN_INTERVAL_SECONDS', '0')
    monkeypatch.setattr(tools.time, 'sleep', lambda _: None)
    tools.wikipedia_search.cache_clear()
    tools._wiki_page.cache_clear()


def test_missing_agent_fails_before_request(monkeypatch):
    monkeypatch.delenv('WIKI_USER_AGENT')
    monkeypatch.setattr(tools.requests, 'get', lambda *a, **kw: pytest.fail('request was made'))
    with pytest.raises(tools.WikipediaError, match='WIKI_USER_AGENT'):
        tools.wikipedia_search('Citibank')


def test_wikipedia_search_requests_search_and_page(monkeypatch):
    responses = iter([
        Response(data={'query': {'search': [{'title': 'Citibank'}]}}),
        Response(data={'query': {'pages': {'1': {'extract': 'Citibank was founded in 1812 and has a long history in the United States.'}}}}),
    ])
    seen = []
    def get(url, **kwargs):
        seen.append(kwargs)
        return next(responses)
    monkeypatch.setattr(tools.requests, 'get', get)
    assert 'Citibank was founded in 1812' in tools.wikipedia_search('Citibank')
    assert seen[0]['params']['list'] == 'search'
    assert seen[1]['params']['prop'] == 'extracts'
    assert 'ExampleProject' in seen[0]['headers']['User-Agent']


def test_retry_429_honors_retry_after(monkeypatch):
    responses = iter([Response(429, headers={'Retry-After': '3'}), Response(data={'query': {}})])
    sleeps = []
    monkeypatch.setattr(tools.requests, 'get', lambda *a, **kw: next(responses))
    monkeypatch.setattr(tools.time, 'sleep', lambda value: sleeps.append(value))
    assert tools._wiki_get({}) == {'query': {}}
    assert sleeps == [3.0]


def test_non_json_and_http_status_have_diagnostics(monkeypatch):
    monkeypatch.setattr(tools.requests, 'get', lambda *a, **kw: Response(403, text='blocked', headers={'Content-Type': 'text/html'}))
    with pytest.raises(tools.WikipediaError, match='HTTP 403.*text/html.*blocked'):
        tools._wiki_get({})
    monkeypatch.setattr(tools.requests, 'get', lambda *a, **kw: Response(data=ValueError('bad json'), text='<html>error', headers={'Content-Type': 'text/html'}))
    with pytest.raises(tools.WikipediaError, match='non-JSON.*text/html'):
        tools._wiki_get({})


def test_network_error_retries_then_fails(monkeypatch):
    calls = []
    def fail(*args, **kwargs):
        calls.append(1)
        raise requests.Timeout('timeout')
    monkeypatch.setattr(tools.requests, 'get', fail)
    with pytest.raises(tools.WikipediaError, match='after 3 attempts: Timeout'):
        tools._wiki_get({})
    assert len(calls) == 3


def test_api_error_is_not_a_success(monkeypatch):
    monkeypatch.setattr(tools.requests, 'get', lambda *a, **kw: Response(data={'error': {'code': 'badrequest'}}))
    with pytest.raises(tools.WikipediaError, match='badrequest'):
        tools._wiki_get({})
