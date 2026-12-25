"""Offline coverage for batching, attribution and retrieval cost accounting."""

from dataclasses import replace

import httpx
import pytest

from benchmarks import get_suite
from harness import rag
from harness.llm.types import Generation, Usage
from harness.searchers import ExaSearcher, Searcher, SearchResponse, SearchResult
from harness.suite import Task
from harness.systems import Catalog, System


async def test_partial_reordered_results_preserve_original_ranks(monkeypatch):
    searcher = ExaSearcher(api_key="test", max_age_hours=12, max_characters=500)
    a, b, c, d = [f"https://example.org/{x}" for x in "abcd"]
    urls = [a, b, c, a, d, "", "https://[bad", "not a url", "https://bad:port", a * 120]
    rows = [
        SearchResult(url=u, title=str(i), highlights=["original"], metadata={"rank": i})
        for i, u in enumerate(urls)
    ]

    async def request(endpoint, payload):
        assert endpoint == "/contents"
        assert payload == {
            "urls": [a, b, c, d],
            "text": {"maxCharacters": 500},
            "maxAgeHours": 12,
            "livecrawlTimeout": 30000,
        }
        return {
            "results": [
                {"url": "https://elsewhere.org", "text": "unrelated"},
                {"url": d, "text": "  "},
                {"url": c, "text": "failed page"},
                {"id": a, "url": "https://redirect.example", "text": "page A"},
            ],
            "statuses": [{"id": c, "status": "error"}],
            "costDollars": {"total": 0.015},
        }

    monkeypatch.setattr(searcher, "_request", request)
    assert await searcher.enrich(rows) == (0.015, True)
    for i, row in enumerate(rows):
        assert (row.url, row.title, row.metadata) == (urls[i], str(i), {"rank": i})
        assert row.evidence == ("page A" if row.url == a else "original")
    await searcher.close()


@pytest.mark.parametrize("price", [None, -1, True, float("nan"), float("inf"), 0.0, 0.003])
async def test_batch_accounting(monkeypatch, price):
    searcher = ExaSearcher(api_key="test")
    rows = [SearchResult(url=f"https://example.org/{i}") for i in range(201)]
    sizes = []

    async def request(endpoint, payload):
        urls = payload["urls"]
        sizes.append(len(urls))
        return {
            "results": [{"url": u, "text": u} for u in reversed(urls)],
            "costDollars": {"total": price if len(sizes) == 2 else 0.01},
        }

    monkeypatch.setattr(searcher, "_request", request)
    assert await searcher.enrich([]) == (0.0, True)
    cost, known = await searcher.enrich(rows)
    assert sizes == [100, 100, 1]
    assert all(r.text == r.url for r in rows)
    assert known == (price in (0.0, 0.003))
    assert cost == pytest.approx(0.023 if price == 0.003 else 0.02)
    await searcher.close()


async def test_batch_failure_is_atomic(monkeypatch):
    searcher = ExaSearcher(api_key="test")
    rows = [SearchResult(url=f"https://example.org/{i}") for i in range(101)]

    async def request(endpoint, payload):
        if len(payload["urls"]) == 1:
            raise httpx.ReadTimeout("timeout")
        return {"results": [{"url": rows[0].url, "text": "page"}]}

    monkeypatch.setattr(searcher, "_request", request)
    with pytest.raises(httpx.ReadTimeout):
        await searcher.enrich(rows)
    assert not any(r.text for r in rows)
    await searcher.close()


@pytest.mark.parametrize("kind", ["search", "rag"])
@pytest.mark.parametrize("search_price,contents_price", [(0.01, 0.02), (None, 0.02), (0.01, None)])
async def test_system_cost(monkeypatch, kind, search_price, contents_price):
    class Model:
        async def generate(self, messages, **kwargs):
            assert "fresh evidence" in messages[-1]["content"]
            return Generation(text="answer", tool_calls=[], usage=Usage(1, 1), cost_usd=0.004)

    async def search(self, query, num_results):
        return SearchResponse(
            results=[SearchResult(url="https://example.org")], cost_usd=search_price
        )

    async def request(self, endpoint, payload):
        return {
            "results": [{"url": "https://example.org", "text": "fresh evidence"}],
            "costDollars": {"total": contents_price},
        }

    monkeypatch.setenv("EXA_API_KEY", "test")
    monkeypatch.setattr(ExaSearcher, "run", search)
    monkeypatch.setattr(ExaSearcher, "_request", request)
    monkeypatch.setattr(rag, "create_client", lambda model: Model())
    spec = Catalog.load().resolve(f"{kind}-exa-auto-highlights")
    system = System(replace(spec, settings={**spec.settings, "enrich_exa_contents": True}))
    result = await system.execute(
        Task("id", "question", "gold"), get_suite("webcode-rag" if kind == "rag" else "publication")
    )
    await system.close()
    retrieval = (search_price or 0) + (contents_price or 0)
    assert result["search_cost_usd"] == pytest.approx(retrieval)
    assert result["total_cost_usd"] == pytest.approx(retrieval + (0.004 if kind == "rag" else 0))
    assert result["cost_known"] == (search_price is not None and contents_price is not None)


async def test_extract_highlight_query(monkeypatch):
    searcher = ExaSearcher(api_key="test", extract_mode="highlights", max_characters=120)
    url = "https://example.org/doc"

    async def request(endpoint, payload):
        assert payload == {"urls": [url], "highlights": {"query": "target", "maxCharacters": 120}}
        return {"results": [{"url": url, "highlights": ["answer"]}]}

    monkeypatch.setattr(searcher, "_request", request)
    assert (await searcher.extract(url, query="target"))[0].evidence == "answer"
    await searcher.close()


async def test_legacy_extractor():
    class Legacy(Searcher):
        async def search(self, query, num_results=10):
            raise AssertionError("unexpected search")

        async def extract(self, url, query=None):
            return [SearchResult(url=url, text="new evidence")]

    row = SearchResult(url="https://example.org", highlights=["snippet"])
    cost, known = await rag.enrich_results(SearchResponse([row], cost_usd=0.01), Legacy())
    assert row.evidence == "new evidence"
    assert cost == 0.01 and not known
