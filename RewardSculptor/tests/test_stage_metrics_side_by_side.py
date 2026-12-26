"""`generate_stage_metrics` collects the model's answers for several stages at
once, and nothing else about it changes: the report, files, events and requests
are those of the plain loop.

No live LLM calls: the real SDK client talks to a stand-in transport. The tests
order threads with events and barriers; none of them measures time. The plain
loop is the same function with `_ask_ahead` switched off.
"""
from __future__ import annotations

import json
import signal
import tempfile
import threading
from collections import Counter
from pathlib import Path

import anthropic
import httpx
import numpy as np
import pytest

from sculptor import mission_metrics
from sculptor.eval import metric_gen
from sculptor.llm import set_llm_log_dir
from sculptor.mission import Mission, Stage
from sculptor.mission_metrics import generate_stage_metrics
from sculptor.refs.synth import synthesize_reference_clip as REAL_SYNTHESIZE

#: Only ever reached by a test that is failing.
PATIENCE = 60

REAL_CLIENT = anthropic.Anthropic

GOOD = '''import numpy as np
def compute_spec(arrays, behavior, meta):
    root = arrays.get("root_link_pos_w"); grav = arrays.get("projected_gravity_b")
    if root is None or grav is None:
        return {"spec_score": 0.0}
    disp = float(np.linalg.norm(root[-1, :, :2].mean(0) - root[0, :, :2].mean(0)))
    up = float(np.mean(grav[..., 2] < -0.85))
    return {"spec_score": float(np.clip((1.0 - np.exp(-disp / 2.0)) * up, 0.0, 1.0))}
'''
BAD = "import os\ndef compute_spec(arrays, behavior, meta):\n    return {'spec_score': 0.5}\n"
SKETCH = {
    "keyframes": [
        {"t": 0.0, "root_z": 0.15, "g_z": -0.6},
        {"t": 1.0, "root_z": 0.20, "g_z": -0.7},
        {"t": 2.5, "root_z": 0.45, "g_z": -0.85},
        {"t": 4.0, "root_z": 0.74, "g_z": -0.98}],
    "duration_s": 4.0, "rationale": "a sketch", "confidence": 0.8,
    "commitments": {
        "start_z_band": [0.10, 0.20], "end_z_band": [0.68, 0.78],
        "end_more_upright_than_start": True}}


def _rehearsing() -> int:
    return sum(t.name == "stage-rehearsal" for t in threading.enumerate())


class Api:
    """The Messages API behind the real SDK client. What it answers depends on
    the request alone. `refuse(kind, stage)` runs first, on the asking thread;
    it may wait, and returns a status code to refuse with, or None."""

    def __init__(self, monkeypatch, refuse=lambda kind, stage: None, bad=()):
        self.requests: list[tuple[str, str, str]] = []
        self.askers: list[str] = []
        self.overlap = False
        self.clients: list[dict] = []
        self._refuse, self._bad = refuse, bad

        def make(**kw):
            self.clients.append(kw)
            return REAL_CLIENT(
                api_key="stub", **{**kw, "max_retries": 0},
                http_client=httpx.Client(transport=httpx.MockTransport(self)))

        monkeypatch.setattr(anthropic, "Anthropic", make)

    def __call__(self, request):
        text = request.content.decode()
        stage = text.split("run fast, stage ")[1].split(".")[0]
        body = json.loads(text)
        if "output_config" not in body:
            kind = "sketch"
        else:
            kind = "review" if "format" in body["output_config"] else "author"
            if kind == "author" and f"synthetic:{stage}" in text:
                kind = "last author"
        asker = threading.current_thread()
        self.requests.append((stage, kind, text))
        self.askers.append(asker.name)
        if asker is threading.main_thread() and _rehearsing():
            self.overlap = True
        status = self._refuse(kind, stage)
        if status is not None:
            return httpx.Response(status, json={
                "type": "error", "error": {"type": "x", "message": "no"}})
        if kind == "sketch":
            answer = json.dumps(SKETCH)
        elif kind == "review":
            answer = json.dumps({
                "approved": True, "concerns": [], "summary": stage,
                "gaming_exploit": ""})
            if stage in self._bad:
                answer = answer[:20]  # a malformed review
        else:
            # The first reply for a "bad" stage fails validation.
            retry = "forbidden import" in text
            source = BAD if stage in self._bad and not retry else GOOD
            answer = f"```python\n{source}# {stage}\n```"
        return httpx.Response(200, json={
            "id": "m", "type": "message", "role": "assistant", "model": "x",
            "content": [{"type": "text", "text": answer}],
            "stop_reason": "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1}})


@pytest.fixture(autouse=True)
def _offline(monkeypatch, tmp_path):
    from sculptor.refs import synth

    monkeypatch.setattr(
        synth, "synthesize_reference_clip", lambda *a, **kw: (None, "offline"))
    monkeypatch.setattr(mission_metrics, "_RATE_LIMIT_WINDOW_S", 0)
    (tmp_path / "temp").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "temp"))
    yield
    set_llm_log_dir(None)
    assert not _rehearsing()
    assert not list((tmp_path / "temp").glob("stage-metric-*"))


@pytest.fixture
def only_a_sketch_helps(monkeypatch):
    """Every metric is rejected until its stage has a sketched clip."""
    from sculptor.refs import synth

    monkeypatch.setattr(synth, "synthesize_reference_clip", REAL_SYNTHESIZE)
    monkeypatch.setattr(
        metric_gen, "validate_generated_metric",
        lambda *a, references=None, **kw: {
            "ok": bool(references), "archetype_scores": {},
            "reasons": [] if references else ["no clip"]})


@pytest.fixture
def quick_validation(monkeypatch):
    monkeypatch.setattr(
        metric_gen, "validate_generated_metric",
        lambda *a, **kw: {"ok": True, "reasons": [], "archetype_scores": {}})


def _mission(root: Path, count: int) -> Mission:
    mission = Mission(
        goal="run fast", decomposition_model="t", decomposition_rationale="t",
        stages=[Stage(
            name=f"s{i}", goal_text=f"run fast, stage s{i}.",
            success_criterion="metric > 0.5", max_iterations=3,
            parent_stage=None, reward_seed_prompt="seed")
            for i in range(count)])
    root.mkdir(parents=True)
    mission.mission_dir = str(root)
    set_llm_log_dir(root)
    return mission


def _files(root: Path) -> dict[str, str]:
    out = {}
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        text = path.read_bytes().decode("latin-1").replace(str(root), "ROOT")
        if path.name == "llm_calls.jsonl":
            rows = [json.loads(line) for line in text.splitlines()]
            # Requests sent together are logged in the order they are answered.
            text = json.dumps(sorted(
                ({**row, "ts": 0} for row in rows), key=json.dumps))
        elif path.name == "meta.json":
            text = json.dumps({**json.loads(text), "recorded_at": 0})
        out[str(path.relative_to(root))] = text
    return out


def _run(mission: Mission, **kw) -> dict:
    """Everything a pass leaves behind."""
    events: list = []
    threads = set()

    def note(event):
        threads.add(threading.current_thread())
        events.append(event)
        raise RuntimeError("a broken listener is ignored")

    report = generate_stage_metrics(mission, on_event=note, **kw)
    root = Path(mission.mission_dir)
    assert threads <= {threading.current_thread()}
    return {
        "report": report, "files": _files(root),
        "events": json.loads(json.dumps(events).replace(str(root), "ROOT")),
        "stages": [stage.to_dict() for stage in mission.stages]}


def _plain_loop(monkeypatch, mission: Mission, **kw) -> dict:
    with monkeypatch.context() as patch:
        patch.setattr(mission_metrics, "_ask_ahead", lambda *a, **kw: {})
        return _run(mission, **kw)


def _unreviewed(result: dict) -> list[str]:
    metas = {name: json.loads(text) for name, text in result["files"].items()
             if name.endswith("meta.json")}
    return [Path(name).parent.name for name, meta in metas.items()
            if meta["accepted"] and meta["review_unavailable"]]


def test_four_stages_wait_at_once_and_validate_one_at_a_time(
        tmp_path, monkeypatch):
    """No author request is answered before three others wait beside it, so
    four stages are ready to validate together."""
    together, threads = threading.Barrier(4), []
    busy, alone = threading.Lock(), []

    def validate(*a, **kw):
        alone.append(busy.acquire(blocking=False))
        threading.Event().wait(0.01)
        if alone[-1]:
            busy.release()
        return {"ok": True, "reasons": [], "archetype_scores": {}}

    monkeypatch.setattr(metric_gen, "validate_generated_metric", validate)

    def refuse(kind, stage):
        threads.append(_rehearsing())
        if kind == "author":
            together.wait(PATIENCE)

    api = Api(monkeypatch, refuse)
    result = _run(_mission(tmp_path / "m", 8))

    assert [row["stage"] for row in result["report"]["generated"]] == [
        f"s{i}" for i in range(8)]
    assert max(threads) == 4
    assert len(alone) == 16 and all(alone)  # rehearsed, then for real
    assert len(api.requests) == 16
    assert set(api.askers) == {"stage-rehearsal"}


def test_a_stage_may_send_several_requests_at_once(
        tmp_path, monkeypatch, quick_validation):
    """Three drafts asked for together, then the usual two requests."""
    import sculptor.eval

    generate = sculptor.eval.generate_objective_metric
    busy, alone, rehearsing = threading.Lock(), [], []

    def drafts_first(goal, out_dir, *, client, **kw):
        together = threading.Barrier(3)

        def ask(number):
            together.wait(PATIENCE)
            client.messages.create(
                model="m", max_tokens=9, output_config={"effort": "high"},
                messages=[{"role": "user", "content": f"{goal} Draft {number}."}])

        drafts = [threading.Thread(target=ask, args=(number,), daemon=True)
                  for number in range(3)]
        for draft in drafts:
            draft.start()
        for draft in drafts:
            draft.join(PATIENCE)
        alone.append(busy.acquire(blocking=False))
        threading.Event().wait(0.01)
        if alone[-1]:
            busy.release()
        return generate(goal, out_dir, client=client, **kw)

    monkeypatch.setattr(
        sculptor.eval, "generate_objective_metric", drafts_first)
    api = Api(monkeypatch, lambda *a: rehearsing.append(_rehearsing()))

    result = _run(_mission(tmp_path / "m", 6))

    assert len(result["report"]["generated"]) == 6
    assert len(alone) == 12 and all(alone)
    assert len(api.requests) == 30 and all(rehearsing)  # none asked twice


def test_rejected_stages_make_their_last_attempt_side_by_side(
        tmp_path, monkeypatch, only_a_sketch_helps):
    plain = Api(monkeypatch)
    expected = _plain_loop(monkeypatch, _mission(tmp_path / "a", 4))
    together = {kind: threading.Barrier(4)
                for kind in ("sketch", "last author", "review")}

    def refuse(kind, stage):
        if kind in together:
            together[kind].wait(PATIENCE)

    api = Api(monkeypatch, refuse)
    result = _run(_mission(tmp_path / "b", 4))

    assert result == expected
    assert [row["stage"] for row in result["report"]["generated"]] == [
        "s0", "s1", "s2", "s3"]
    assert Counter(api.requests) == Counter(plain.requests)
    assert set(api.askers) == {"stage-rehearsal"}


@pytest.mark.parametrize("status", [400, 429])
@pytest.mark.parametrize("fails", ["sketch", "last author", "review"])
def test_an_api_error_in_a_last_attempt_ends_as_in_the_plain_loop(
        tmp_path, monkeypatch, only_a_sketch_helps, status, fails):
    def refuse(kind, stage):
        return status if (kind, stage) == (fails, "s1") else None

    Api(monkeypatch, refuse)
    expected = _plain_loop(monkeypatch, _mission(tmp_path / "a", 4))
    api = Api(monkeypatch, refuse)
    result = _run(_mission(tmp_path / "b", 4))

    assert result == expected
    assert _unreviewed(result) == (["s1"] if fails == "review" else [])
    assert not api.overlap


@pytest.mark.parametrize("candidates", [1, 2])
def test_nothing_changes_but_the_waiting(tmp_path, monkeypatch, candidates):
    """Real validation. s1 needs a second try and its review is malformed, s2
    has a clip, and s3's span is still open, so only the loop may ask for it."""
    from sculptor.reference import save_clip
    from sculptor.refs import spans

    monkeypatch.setenv("RS_REFERENCE_ROOT", str(tmp_path / "refs"))
    monkeypatch.setenv("RS_SETTLE_RESET", "0")
    (tmp_path / "refs" / "g1" / "clip").mkdir(parents=True)
    t = np.arange(200) / 50
    save_clip(tmp_path / "refs" / "g1" / "clip" / "clip.npz", {
        "fps": 50.0, "root_pos_z": 0.78 + 0.01 * np.sin(8 * t),
        "root_vel_z": 0.08 * np.cos(8 * t),
        "root_quat_wxyz": np.tile([1.0, 0, 0, 0], (200, 1)), "meta": {}})

    def select(*a, **kw):
        assert not _rehearsing()
        return None, "whole_clip"

    monkeypatch.setattr(spans, "select_reference_span", select)

    def mission(name):
        built = _mission(tmp_path / name, 5)
        for stage in built.stages[2:4]:
            stage.reference_clip_id = "clip"
            stage.reference_robot = "g1"
        built.stages[2].reference_span_start_s = 0.5
        built.stages[2].reference_span_end_s = 3.0
        return built

    with monkeypatch.context() as patch:
        plain = Api(patch, bad={"s1"})
        expected = _plain_loop(
            monkeypatch, mission("a"), n_candidates=candidates)
    api = Api(monkeypatch, bad={"s1"})
    result = _run(mission("b"), n_candidates=candidates)

    assert result == expected
    assert _unreviewed(result) == ["s1"]
    assert Counter(api.requests) == Counter(plain.requests)  # byte for byte
    assert not api.overlap
    assert {stage for (stage, _, _), asker in zip(api.requests, api.askers)
            if asker == "MainThread"} == {"s3"}


@pytest.mark.parametrize("status", [400, 401, 429, 529])
@pytest.mark.parametrize("fails", ["reviews and all after", "s1's reviews",
                                   "s2's authors", "everything"])
def test_after_an_api_error_each_stage_ends_as_in_the_plain_loop(
        tmp_path, monkeypatch, quick_validation, status, fails):
    """A metric whose review fails is accepted unreviewed. All four author
    requests are answered before the first review fails here, and still an
    outage lets in no more unreviewed metrics than the plain loop does: one."""
    def api():
        down, authors = threading.Event(), threading.Barrier(4)

        def refuse(kind, stage):
            if fails == "reviews and all after":
                if kind == "review":
                    down.set()
                elif _rehearsing():
                    authors.wait(PATIENCE)
                    return None
                return status if down.is_set() else None
            hit = {"s1's reviews": (kind, stage) == ("review", "s1"),
                   "s2's authors": (kind, stage) == ("author", "s2"),
                   "everything": True}[fails]
            return status if hit else None

        return Api(monkeypatch, refuse)

    api()
    expected = _plain_loop(monkeypatch, _mission(tmp_path / "a", 4))
    ahead = api()
    result = _run(_mission(tmp_path / "b", 4))

    assert result == expected
    assert _unreviewed(result) == {
        "reviews and all after": ["s0"], "s1's reviews": ["s1"]}.get(fails, [])
    assert not ahead.overlap


@pytest.mark.parametrize(("status", "waits"), [(429, [60]), (529, [])])
def test_an_api_error_ends_the_rehearsals_and_a_rate_limit_is_waited_out(
        tmp_path, monkeypatch, quick_validation, status, waits):
    """The rehearsals may have caused the rate limit themselves, so they must
    not be what the loop's own requests fail on."""
    slept = []
    monkeypatch.setattr(mission_metrics, "_RATE_LIMIT_WINDOW_S", 60)
    monkeypatch.setattr(mission_metrics.time, "sleep", slept.append)
    api = Api(monkeypatch, lambda kind, stage: status if _rehearsing() else None)

    result = _run(_mission(tmp_path / "m", 8))

    assert api.askers.count("stage-rehearsal") <= 4  # what was under way
    assert slept == waits
    assert len(result["report"]["generated"]) == 8
    assert _unreviewed(result) == []


def test_an_answer_is_used_only_for_the_very_same_request(
        tmp_path, monkeypatch, quick_validation):
    api = Api(monkeypatch)
    mission = _mission(tmp_path / "m", 3)

    def change_s1(event):
        if api.requests:  # the rehearsals are over
            mission.stages[1].goal_text = (
                "run fast, stage s1. Now backwards.")

    changed = generate_stage_metrics(mission, on_event=change_s1)

    asked = [text for (_, _, text), asker in zip(api.requests, api.askers)
             if asker == "MainThread"]
    assert len(changed["generated"]) == 3
    assert len(asked) == 2 and all("Now backwards." in text for text in asked)


@pytest.mark.parametrize("why", ["one stage", "own client", "no client", "no thread"])
def test_the_plain_loop_is_what_is_left(
        tmp_path, monkeypatch, quick_validation, why):
    api = Api(monkeypatch)
    expected = _plain_loop(monkeypatch, _mission(tmp_path / "a", 2))
    api.requests.clear()
    api.clients.clear()
    kw = {}
    if why == "one stage":
        kw["only_stages"] = ["s1"]
    elif why == "own client":
        kw["client"] = anthropic.Anthropic(timeout=240.0)
    elif why == "no client":
        def no_client(**kw):
            raise anthropic.AnthropicError("no key")

        monkeypatch.setattr(anthropic, "Anthropic", no_client)
    elif why == "no thread":
        def no_thread(self):
            raise RuntimeError("can't start new thread")

        monkeypatch.setattr(threading.Thread, "start", no_thread)

    result = _run(_mission(tmp_path / "b", 2), **kw)

    assert set(api.askers) == {"MainThread"}
    if why == "no client":
        assert len(result["report"]["rejected"]) == 2
    elif why == "one stage":
        assert [row["stage"] for row in result["report"]["generated"]] == ["s1"]
    else:
        assert result == expected
        # The rehearsals' client is the one metric generation makes itself.
        assert why == "own client" or all(
            made == api.clients[0] for made in api.clients[1:])


def test_ctrl_c_during_the_rehearsals_sends_and_writes_nothing_more(
        tmp_path, monkeypatch, quick_validation):
    waiting, answer = threading.Barrier(4), threading.Event()

    def refuse(kind, stage):
        if waiting.wait(PATIENCE) == 0:
            signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)
        answer.wait(PATIENCE)

    api = Api(monkeypatch, refuse)
    mission = _mission(tmp_path / "m", 6)
    # A test run started in the background ignores the signal otherwise.
    handler = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        with pytest.raises(KeyboardInterrupt):
            generate_stage_metrics(mission)
    finally:
        signal.signal(signal.SIGINT, handler)
    before = _files(tmp_path / "m")
    answer.set()
    for thread in threading.enumerate():
        if thread.name == "stage-rehearsal":
            assert thread.daemon  # the process does not wait for it
            thread.join(PATIENCE)

    assert len(api.requests) == 4
    assert _files(tmp_path / "m") == before
