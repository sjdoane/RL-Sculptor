"""`extract_all` asks Claude about a few papers at once; everything else stays
one paper at a time, in queue order, on the calling thread."""

from __future__ import annotations

import json
import threading
import types

import anthropic
import httpx
import pytest

import sculptor.kg.extract as X
from sculptor.kg.schema import Paper, make_paper_id
from sculptor.kg.store import SculptorKG
from sculptor.llm import LOG_BASENAME, set_llm_log_dir

EVIDENCE = "a verbatim snippet that is long enough"


def _aid(i: int) -> str:
    return f"2401.{10000 + i}"


def _payload(i: int) -> X.ExtractionPayload:
    """Every paper names the same technique, so the merge order shows."""
    return X.ExtractionPayload.model_validate({
        "techniques": [
            {"name": "shared", "description": f"paper {i} " * (1 + i % 3),
             "tags": [f"t{i}"], "evidence": EVIDENCE},
            {"name": f"own_{i}", "description": "d", "evidence": EVIDENCE}],
        "failure_modes": [
            {"name": "slip", "description": f"seen in {i}", "symptoms": [f"s{i}"],
             "environment_tag": f"env{i}", "evidence": EVIDENCE}],
        "paper_to_technique": [{"technique": "shared"}],
        "technique_to_failure_mode": [
            {"technique": "shared", "failure_mode": "slip"},
            # Known to the graph only once the paper before this one is written.
            {"technique": f"own_{i - 1}", "failure_mode": "slip"}],
    })


class _Claude:
    """`answer(i)` runs on the thread that asked about paper `i`."""

    def __init__(self, answer=_payload) -> None:
        self.answer, self.messages = answer, self
        self.lock = threading.Lock()
        self.open = self.peak = 0
        self.asked: list[tuple[int, bool, str]] = []

    def parse(self, **kw):
        prompt = "\n".join(m["content"] for m in kw["messages"])
        i = int(prompt.split("<arxiv_id>2401.")[1][:5]) - 10000
        with self.lock:
            self.open += 1
            self.peak = max(self.peak, self.open)
            on_caller = threading.current_thread() is threading.main_thread()
            self.asked.append((i, on_caller, prompt))
        try:
            return types.SimpleNamespace(parsed_output=self.answer(i), content=[])
        finally:
            with self.lock:
                self.open -= 1


@pytest.fixture
def run(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("time.time", lambda: 1.7e9)

    def _run(claude, n, *, ahead=4, progress_cb=None, abstract=""):
        monkeypatch.setattr(anthropic, "Anthropic", lambda *a, **k: claude)
        # 0 = the plain loop: every paper is asked on the calling thread.
        monkeypatch.setattr(X, "MAX_ASKS_AHEAD", ahead, raising=False)
        db = tmp_path / f"{len(list(tmp_path.iterdir()))}.db"
        with SculptorKG(db) as kg:
            for i in range(n):
                kg.add_node(Paper(
                    id=make_paper_id(_aid(i)), arxiv_id=_aid(i),
                    title=f"Paper {i}", abstract=abstract, ingested_at=1.0))
            progress: list = []
            capsys.readouterr()
            try:
                results = X.extract_all(
                    store=kg, progress_cb=progress_cb or (
                        lambda *a: progress.append(a)))
            except KeyboardInterrupt:
                results = None
            # Everything but the edges' created_at stamps.
            graph = (
                kg._conn.execute("select id, kind, data from nodes").fetchall(),
                [(e.src, e.dst, e.relation, e.data) for n_ in kg.find_nodes()
                 for e, _ in kg.neighbors(n_.id, direction="out")])
        return types.SimpleNamespace(
            results=results, progress=progress, printed=capsys.readouterr(),
            graph=graph)
    return _run


def test_four_papers_wait_for_claude_together_and_never_more(run):
    together = threading.Barrier(4)

    def answer(i):
        if i < 4:
            together.wait(timeout=10)  # breaks if they are asked one by one
        return _payload(i)

    claude = _Claude(answer)
    out = run(claude, 9)
    assert [r.error for r in out.results] == [None] * 9
    assert claude.peak == 4


def test_same_graph_records_and_output_when_answers_arrive_backwards(run):
    def broken(i):
        if i == 2:
            raise ValueError("unreadable answer")
        return None if i == 5 else _payload(i)  # 5: refused, nothing parsed

    later = [threading.Event() for _ in range(8)]

    def backwards(i):  # each group of four answers last paper first
        if i % 4 != 3:
            later[i + 1].wait(timeout=2)
        later[i].set()
        return broken(i)

    alone, together = _Claude(broken), _Claude(backwards)
    before, after = run(alone, 8, ahead=0), run(together, 8)
    assert (alone.peak, together.peak) == (1, 4)
    assert after.graph == before.graph
    assert after.results == before.results
    assert [bool(r.error) for r in after.results] == [i in (2, 5) for i in range(8)]
    assert after.progress == before.progress == [
        (i + 1, 8, f"Paper {i}") for i in range(8)]
    assert after.printed == before.printed
    assert {a[::2] for a in together.asked} == {a[::2] for a in alone.asked}


def _api_error(kind) -> anthropic.APIError:
    """As the SDK raises it once its own retries are used up."""
    request = httpx.Request("POST", "http://api.test")
    if isinstance(kind, int):
        return anthropic.APIStatusError(
            f"error {kind}", response=httpx.Response(kind, request=request), body=None)
    err = anthropic.APIConnectionError(request=request)
    err.__cause__ = kind("gone")
    return err


@pytest.mark.parametrize("kind", [429, 503, 529, httpx.ConnectError])
def test_papers_the_api_turned_away_are_asked_again_one_at_a_time(run, kind):
    def answer(i):
        if threading.current_thread() is not threading.main_thread():
            raise _api_error(kind)
        return _payload(i)

    claude = _Claude(answer)
    out = run(claude, 9)
    assert [r.error for r in out.results] == [None] * 9
    plain = _Claude()
    assert out.graph == run(plain, 9, ahead=0).graph
    ahead = [i for i, on_caller, _ in claude.asked if not on_caller]
    assert sorted(ahead) == list(range(4))
    # The prompt never turns into "your answer was not valid JSON, error 429".
    assert {a[::2] for a in claude.asked} == {a[::2] for a in plain.asked}


def test_a_lost_answer_is_not_paid_for_again(run):
    def answer(i):
        if i == 1:  # cut off after Claude had started to work on it
            raise _api_error(httpx.ReadError)
        return _payload(i)

    alone, together = _Claude(answer), _Claude(answer)
    before, after = run(alone, 9, ahead=0), run(together, 9)
    assert [bool(r.error) for r in after.results] == [i == 1 for i in range(9)]
    assert (after.results, after.graph) == (before.results, before.graph)
    assert sorted(a[::2] for a in together.asked) == sorted(a[::2] for a in alone.asked)
    # Papers 0 to 4 were already asked; the rest go one at a time.
    assert [i for i, on_caller, _ in together.asked if on_caller] == [5, 6, 7, 8]


def test_rate_limit_that_stays_is_recorded_as_before(run):
    def answer(i):
        raise _api_error(429)

    out = run(_Claude(answer), 3)
    assert [r.error for r in out.results] == ["APIStatusError: error 429"] * 3
    assert out.results == run(_Claude(answer), 3, ahead=0).results


def test_stopped_half_way_keeps_what_was_written_and_asks_no_further(run):
    def stop_at_fourth(done, total, title):
        if done == 4:
            raise KeyboardInterrupt

    claude = _Claude()
    out = run(claude, 12, progress_cb=stop_at_fourth)
    assert out.results is None
    written = [n for n in out.graph[0] if '"extracted": true' in n[2]]
    assert len(written) == 3
    assert {i for i, *_ in claude.asked} <= set(range(6))


def test_one_paper_uses_no_thread(run):
    claude = _Claude()
    run(claude, 1)
    assert [on_caller for _, on_caller, _ in claude.asked] == [True]


def test_calls_reach_the_callers_provenance_log_as_whole_lines(run, tmp_path):
    logs = tmp_path / "logs"
    set_llm_log_dir(logs)
    try:
        run(_Claude(), 24, abstract="long abstract " * 1800)
    finally:
        set_llm_log_dir(None)
    lines = (logs / LOG_BASENAME).read_text().splitlines()
    assert len(lines) == 24
    assert all(len(json.loads(line)["user"]) > 25_000 for line in lines)
