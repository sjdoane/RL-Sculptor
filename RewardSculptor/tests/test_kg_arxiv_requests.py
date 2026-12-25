"""How often ingest asks the arXiv API, and how long it waits for it.

HTTP is stubbed below the real `arxiv` client, so its own retry and spacing
count too. Nothing is fetched and nothing is slept.
"""

from __future__ import annotations

import re
import time
import urllib.error
from urllib.parse import parse_qsl, urlsplit

import pytest
import requests
import yaml

from sculptor.kg import ingest
from sculptor.kg.schema import Paper, make_paper_id
from sculptor.kg.store import SculptorKG

FULL_BACKOFF_S = sum(ingest._ARXIV_RETRY_DELAYS_S)
NOT_FOUND = "error: HTTPError: HTTP Error 404: Not Found"
WELL_FORMED = re.compile(r"\d\d(0[1-9]|1[0-2])\.\d{4,5}|[a-z-]+/\d{7}")


def _entry(arxiv_id: str) -> str:
    return (
        f"<entry><id>http://arxiv.org/abs/{arxiv_id}v3</id>"
        "<updated>2020-01-02T00:00:00Z</updated>"
        "<published>2019-01-02T00:00:00Z</published>"
        f"<title>Title of {arxiv_id}</title>"
        f"<summary>Abstract of {arxiv_id}</summary>"
        f"<author><name>Author of {arxiv_id}</name></author>"
        '<arxiv:primary_category xmlns:arxiv="http://arxiv.org/schemas/atom" '
        'term="cs.RO"/><category term="cs.RO"/>'
        f'<link href="http://arxiv.org/abs/{arxiv_id}v3"/></entry>'
    )


def _feed(*entries: str) -> bytes:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<feed xmlns="http://www.w3.org/2005/Atom"><opensearch:totalResults '
        'xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/">'
        f"{max(len(entries), 1)}</opensearch:totalResults>"
        + "".join(entries) + "</feed>"
    ).encode()


class FakeArxiv:
    """Has every well-formed paper except those in `unknown`."""

    def __init__(self) -> None:
        self.unknown: set[str] = set()
        self.asked: list[list[str]] = []    # id_list of each API request
        self.slept: list[float] = []
        # (request number, ids) -> (status, body), an exception, or None
        self.fault = lambda _n, _ids: None

    def send(self, _adapter, request, **_kwargs):
        query = dict(parse_qsl(urlsplit(request.url).query))
        ids = query["id_list"].split(",")
        self.asked.append(ids)
        answer = self.fault(len(self.asked), ids)
        if isinstance(answer, Exception):
            raise answer
        if answer is None and not all(map(WELL_FORMED.fullmatch, ids)):
            answer = 400, _feed(
                "<entry><id>http://arxiv.org/api/errors#incorrect_id_format"
                "</id><title>Error</title></entry>")
        if answer is None:
            # arXiv returns 10 papers unless it is asked for more.
            limit = int(query.get("max_results", 10))
            answer = 200, _feed(
                *(_entry(i) for i in ids[:limit] if i not in self.unknown))
        response = requests.Response()
        response.status_code, response._content = answer
        response.url, response.request = request.url, request
        return response

    def download_pdf(self, url, dest, *, timeout_s):
        arxiv_id = url.removeprefix("https://arxiv.org/pdf/").removesuffix(".pdf")
        if arxiv_id in self.unknown or not WELL_FORMED.fullmatch(arxiv_id):
            raise urllib.error.HTTPError(url, 404, "Not Found", None, None)
        dest.write_bytes(b"%PDF-1.4 fake")


@pytest.fixture
def arxiv_api(monkeypatch):
    fake = FakeArxiv()
    monkeypatch.setattr(
        requests.adapters.HTTPAdapter, "send",
        lambda adapter, request, **kw: fake.send(adapter, request, **kw))
    monkeypatch.setattr(time, "sleep", fake.slept.append)
    monkeypatch.setattr(ingest, "_download_pdf_with_timeout", fake.download_pdf)
    monkeypatch.setattr(ingest, "_extract_full_text", lambda _path: "body")
    return fake


@pytest.fixture
def add(tmp_path):
    """Ingest seeds, return (results, {arxiv_id: Paper})."""
    with SculptorKG(tmp_path / "graph.db") as store:
        def _add(*seeds):
            path = tmp_path / "seeds.yml"
            path.write_text(yaml.safe_dump({"papers": list(seeds)}))
            results = ingest.ingest_from_seeds(path, store=store)
            return results, {
                p.arxiv_id: p for p in store.find_nodes(kind="Paper")}
        _add.store = store
        yield _add


def test_unknown_paper_is_reported_without_the_backoff(arxiv_api, add):
    arxiv_api.unknown = {"2401.99999"}
    results, papers = add("2401.99999")
    assert results == {"2401.99999": NOT_FOUND}
    assert papers == {}
    # Asked once more, no sooner than arXiv allows.
    assert len(arxiv_api.asked) == 2
    assert arxiv_api.slept == [3.0]


def test_empty_feed_for_a_paper_that_exists_is_asked_for_again(arxiv_api, add):
    arxiv_api.fault = lambda n, _ids: (200, _feed()) if n == 1 else None
    _results, papers = add("2401.00001", "2401.00002")
    assert [p.title for p in papers.values()] == [
        "Title of 2401.00001", "Title of 2401.00002"]
    assert len(arxiv_api.asked) == 2
    assert arxiv_api.slept == [3.0]


def test_papers_of_one_action_share_one_request(arxiv_api, add):
    more = [f"2402.000{i}" for i in range(10, 20)]
    seeds = ["2401.00002", "1707.06347v2", "cs/0112017", "2401.00001", *more]
    results, papers = add(*seeds)
    assert list(results.items()) == [(s, "ingested") for s in seeds]
    assert arxiv_api.asked == [
        ["2401.00002", "1707.06347", "cs/0112017", "2401.00001", *more]]
    assert arxiv_api.slept == []
    for arxiv_id in arxiv_api.asked[0]:
        paper = papers[arxiv_id]
        assert (paper.title, paper.authors, paper.year, paper.abstract) == (
            f"Title of {arxiv_id}", [f"Author of {arxiv_id}"], 2019,
            f"Abstract of {arxiv_id}")


def test_bad_ids_do_not_cost_the_other_papers_theirs(arxiv_api, add):
    arxiv_api.unknown = {"2401.99999"}
    # 2413 has no such month: arXiv answers a request with it by an error.
    results, papers = add(
        "2413.00001", "2401.00001", "2401.99999", "2401.00002")
    assert results == {
        "2413.00001": NOT_FOUND, "2401.00001": "ingested",
        "2401.99999": NOT_FOUND, "2401.00002": "ingested"}
    assert papers["2401.00001"].title == "Title of 2401.00001"
    assert papers["2401.00002"].title == "Title of 2401.00002"
    assert sum(arxiv_api.slept) < 15


def test_permanent_rate_limit_is_waited_out_once(arxiv_api, add):
    arxiv_api.fault = lambda _n, _ids: (429, b"Rate exceeded.")
    seeds = [{"arxiv_id": f"2401.0000{i}", "title": f"Seed {i}"}
             for i in range(1, 6)]
    results, papers = add(*seeds)
    # As before, a paper falls back to its seed's metadata.
    assert set(results.values()) == {"ingested"} and len(results) == 5
    assert sorted(p.title for p in papers.values()) == [
        f"Seed {i}" for i in range(1, 6)]
    # The client's own second try adds one gap per attempt.
    attempts = len(ingest._ARXIV_RETRY_DELAYS_S)
    assert sum(arxiv_api.slept) == pytest.approx(
        FULL_BACKOFF_S + 3 * attempts, abs=1)
    assert len(arxiv_api.asked) == 2 * attempts


@pytest.mark.parametrize("fault", [
    (429, b"Rate exceeded."),
    (200, b"Rate exceeded."),   # not a feed, so not an answer either
    requests.exceptions.ConnectionError("connection dropped"),
])
def test_faults_are_still_retried_on_the_schedule(arxiv_api, add, fault):
    arxiv_api.fault = lambda _n, _ids: (
        fault if sum(arxiv_api.slept) < 30 else None)
    _results, papers = add("2401.00001", "2401.00002")
    assert [p.title for p in papers.values()] == [
        "Title of 2401.00001", "Title of 2401.00002"]
    assert [s for s in arxiv_api.slept if s >= 10] == [10.0, 30.0]


def test_fault_of_the_shared_request_only_lets_each_paper_ask(arxiv_api, add):
    arxiv_api.fault = lambda _n, ids: (500, b"") if len(ids) > 1 else None
    _results, papers = add("2401.00001", "2401.00002")
    assert [p.title for p in papers.values()] == [
        "Title of 2401.00001", "Title of 2401.00002"]
    assert all(s < 10 for s in arxiv_api.slept)


def test_only_missing_papers_are_asked_for(arxiv_api, add):
    add("2401.00001", "2401.00002")
    arxiv_api.asked.clear()
    results, _papers = add("2401.00001", "2401.00002")
    assert set(results.values()) == {"already_present"}
    assert arxiv_api.asked == []
    add("2401.00001", "2401.00003", "2401.00002")
    assert arxiv_api.asked == [["2401.00003"]]


def test_healing_stubs_shares_one_request(arxiv_api, add):
    ids = ["2401.00001", "2401.00002", "2401.00003"]
    for arxiv_id in ids:
        add.store.add_node(Paper(
            id=make_paper_id(arxiv_id), arxiv_id=arxiv_id,
            title=f"arxiv:{arxiv_id}"))
    assert ingest.heal_stub_titles(store=add.store) == dict.fromkeys(
        ids, "healed")
    assert [sorted(asked) for asked in arxiv_api.asked] == [ids]
