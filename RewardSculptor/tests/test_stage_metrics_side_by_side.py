"""The stages of a mission wait for the model side by side, and nothing else
about `generate_stage_metrics` changes: same requests, report, files and
events as one stage after another.

No live LLM calls. The tests order threads with events and barriers and count
requests; none of them measures time. Asking for one stage by name takes the
path without threads, so stage-by-stage passes are the reference here.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path
from types import SimpleNamespace

import anthropic
import httpx
import pytest

import sculptor.eval as evaluation
from sculptor import mission_metrics
from sculptor.eval import metric_gen
from sculptor.llm import set_llm_log_dir
from sculptor.mission import Mission, Stage
from sculptor.mission_metrics import generate_stage_metrics

#: Only ever reached by a test that is failing.
PATIENCE = 60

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


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    from sculptor.refs import synth

    monkeypatch.setattr(
        synth, "synthesize_reference_clip", lambda *a, **kw: (None, "offline"))
    monkeypatch.setattr(mission_metrics, "_REVIEW_PAUSE_S", 0, raising=False)


@pytest.fixture
def quick_validation(monkeypatch):
    monkeypatch.setattr(
        metric_gen, "validate_generated_metric",
        lambda *a, **kw: {"ok": True, "reasons": [], "archetype_scores": {}})


def _mission(root: Path, count: int) -> Mission:
    mission = Mission(
        goal="trot far", decomposition_model="t", decomposition_rationale="t",
        stages=[Stage(
            name=f"s{i}", goal_text=f"trot forward, stage s{i}.",
            success_criterion="metric > 0.5", max_iterations=3,
            parent_stage=None, reward_seed_prompt="seed")
            for i in range(count)])
    root.mkdir(parents=True)
    mission.mission_dir = str(root)
    return mission


def _one_after_another(mission: Mission, **kw) -> dict:
    report: dict[str, list] = {"generated": [], "rejected": [], "skipped": []}
    for stage in mission.stages:
        for key, rows in generate_stage_metrics(
                mission, only_stages=[stage.name], **kw).items():
            report[key] += rows
    return report


def _refs(mission: Mission) -> list:
    return [stage.steering_metric for stage in mission.stages]


def _files(mission: Mission) -> dict[str, str]:
    root = Path(mission.mission_dir)
    out = {}
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        text = path.read_text(encoding="utf-8").replace(str(root), "ROOT")
        if path.name == "llm_calls.jsonl":
            rows = [json.loads(line) for line in text.splitlines()]
            text = json.dumps([{**row, "ts": 0} for row in rows])
        elif path.name == "meta.json":
            text = json.dumps({**json.loads(text), "recorded_at": 0})
        out[str(path.relative_to(root))] = text
    return out


def _api_error(status: int, **headers: str) -> anthropic.APIStatusError:
    response = httpx.Response(
        status, headers=headers,
        request=httpx.Request("POST", "https://api.invalid/v1/messages"))
    kind = {
        400: anthropic.BadRequestError, 401: anthropic.AuthenticationError,
        408: anthropic.APIStatusError, 429: anthropic.RateLimitError,
    }.get(status, anthropic.InternalServerError)
    return kind(f"status {status}", response=response, body=None)


class Model:
    """Answers by request only, never by order. `before(kind, stage)` runs
    first, on the asking thread, and may wait or raise."""

    def __init__(self, before=lambda kind, stage: None, source=lambda stage: GOOD):
        self.messages = self
        self.requests: dict[str, list] = {}
        self._before, self._source = before, source

    def _take(self, kind: str, kw: dict) -> str:
        text = json.dumps(kw, sort_keys=True, default=str)
        stage = text.split("trot forward, stage ")[1].split(".")[0]
        self.requests.setdefault(stage, []).append((kind, text))
        self._before(kind, stage)
        return stage

    def create(self, **kw):
        source = self._source(self._take("author", kw))
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=f"```python\n{source}```")],
            stop_reason="end_turn", usage=None)

    def parse(self, **kw):
        self._take("review", kw)
        return SimpleNamespace(content=[], usage=None, parsed_output=kw["output_format"](
            approved=True, concerns=[], summary="fine", gaming_exploit=""))

    @property
    def count(self) -> int:
        return sum(map(len, self.requests.values()))


def test_four_stages_wait_for_the_model_at_once_and_never_more(
        tmp_path, quick_validation):
    """Every request needs three others at the same time to get through."""
    together, lock, live, peak = threading.Barrier(4), threading.Lock(), 0, 0

    def before(kind, stage):
        nonlocal live, peak
        if kind != "author":
            return
        with lock:
            live += 1
            peak = max(peak, live)
        together.wait(PATIENCE)
        with lock:
            live -= 1

    mission = _mission(tmp_path / "m", 8)
    report = generate_stage_metrics(mission, client=Model(before))

    assert [row["stage"] for row in report["generated"]] == [
        f"s{i}" for i in range(8)]
    assert peak == 4


def test_same_requests_report_files_and_events_as_one_after_another(tmp_path):
    """Real validation. s1 is rejected, s2 gets no usable reply, and the
    replies arrive in the opposite order of the stages."""
    def source(stage):
        return BAD if stage == "s1" else GOOD

    def fail_s2(kind, stage):
        if stage == "s2":
            raise _api_error(400)

    answered = {f"s{i}": threading.Event() for i in range(5)}
    answered["s4"].set()

    def last_stage_first(kind, stage):
        assert answered[f"s{int(stage[1]) + 1}"].wait(PATIENCE)
        answered[stage].set()
        fail_s2(kind, stage)

    seen: dict[str, list] = {"serial": [], "together": []}
    threads = set()

    def note(event):
        threads.add(threading.current_thread())
        seen["together"].append(event)
        raise RuntimeError("a broken listener is ignored")

    serial, together = _mission(tmp_path / "a", 4), _mission(tmp_path / "b", 4)
    serial_model, model = Model(fail_s2, source), Model(last_stage_first, source)
    expected = _one_after_another(
        serial, client=serial_model, on_event=seen["serial"].append)
    report = generate_stage_metrics(together, client=model, on_event=note)

    assert [row["stage"] for row in report["generated"]] == ["s0", "s3"]
    assert [row["stage"] for row in report["rejected"]] == ["s1", "s2"]
    assert report == expected
    assert _refs(together) == _refs(serial)
    assert seen["together"] == seen["serial"]
    assert threads == {threading.current_thread()}
    assert model.requests == serial_model.requests  # byte for byte
    assert _files(together) == _files(serial)


def test_a_stages_own_work_never_overlaps_and_keeps_its_context(
        tmp_path, monkeypatch):
    """Validation, sandboxes and files stay one stage at a time, so a busy
    machine is no closer to the sandbox's time limit than before."""
    together, busy, log_dirs = threading.Barrier(4), threading.Lock(), []

    def work():
        assert busy.acquire(blocking=False), "two stages at work at once"
        threading.Event().wait(0.01)
        busy.release()

    def generate(goal, out_dir, *, client, on_event, **kw):
        from sculptor.llm import _LOG_DIR

        log_dirs.append(_LOG_DIR.get())
        set_llm_log_dir(out_dir)
        for _ in range(3):
            work()
            client.messages.create()
        work()
        return {"accepted": _LOG_DIR.get() == str(out_dir)}

    monkeypatch.setattr(evaluation, "generate_objective_metric", generate)
    client = SimpleNamespace(messages=SimpleNamespace(
        create=lambda: together.wait(PATIENCE)))
    set_llm_log_dir("caller")
    try:
        report = generate_stage_metrics(_mission(tmp_path / "m", 4), client=client)
        from sculptor.llm import _LOG_DIR

        assert _LOG_DIR.get() == "caller"
    finally:
        set_llm_log_dir(None)
    assert len(report["generated"]) == 4, report["rejected"]
    assert log_dirs == ["caller"] * 4


@pytest.mark.parametrize("only", [None, ["s1"]])
def test_one_stage_starts_no_thread(tmp_path, monkeypatch, only):
    monkeypatch.setattr(mission_metrics, "_generate_side_by_side", None)
    got = []
    monkeypatch.setattr(
        evaluation, "generate_objective_metric",
        lambda goal, out_dir, **kw: got.append(
            (threading.current_thread(), kw["client"])) or {"accepted": True})
    mission, client = _mission(tmp_path / "m", 3), object()
    if only is None:
        mission.stages[0].steering_metric = mission.stages[2].steering_metric = "x"

    report = generate_stage_metrics(mission, client=client, only_stages=only)

    assert [row["stage"] for row in report["generated"]] == ["s1"]
    assert got == [(threading.current_thread(), client)]


def test_the_shared_client_is_the_one_a_single_stage_makes(
        tmp_path, monkeypatch, quick_validation):
    made = []

    def make(**kw):
        made.append(kw)
        return Model()

    monkeypatch.setattr(anthropic, "Anthropic", make)
    generate_stage_metrics(_mission(tmp_path / "a", 1))
    generate_stage_metrics(_mission(tmp_path / "b", 4))
    assert len(made) == 2 and made[0] == made[1]


def test_without_a_usable_client_every_stage_says_so(tmp_path, monkeypatch):
    def no_key(**kw):
        raise anthropic.AnthropicError("no key")

    monkeypatch.setattr(anthropic, "Anthropic", no_key)
    report = generate_stage_metrics(_mission(tmp_path / "a", 3))
    assert report == _one_after_another(_mission(tmp_path / "b", 3))
    assert [row["reason"] for row in report["rejected"]] == [
        "AnthropicError: no key"] * 3


def _losses(run, mission: Mission, before, **kw) -> dict[str, list[str]]:
    """Stages left without a metric, and metrics accepted without a review."""
    report = run(mission, client=Model(before), **kw)
    metas = {p.parent.name: json.loads(p.read_text(encoding="utf-8"))
             for p in Path(mission.mission_dir).rglob("meta.json")}
    return {
        "no metric": [row["stage"] for row in report["rejected"]],
        "no review": sorted(name for name, meta in metas.items()
                            if meta["accepted"] and meta["review_unavailable"])}


def _refuse(numbers: range):
    lock, count = threading.Lock(), iter(range(1000))

    def before(kind, stage):
        with lock:
            number = next(count)
        if number in numbers:
            raise _api_error(429 if number % 2 else 529)

    return before


@pytest.mark.parametrize("first", [1, 2, 3, 4, 5, 6, 8, 11, 100])
def test_a_busy_api_costs_no_more_stages_than_one_after_another(
        tmp_path, quick_validation, first):
    """The API turns away the first requests, then recovers (or never does)."""
    serial = _losses(
        _one_after_another, _mission(tmp_path / "a", 5), _refuse(range(first)))
    together = _losses(
        generate_stage_metrics, _mission(tmp_path / "b", 5), _refuse(range(first)))
    assert len(together["no metric"]) <= len(serial["no metric"])
    assert together["no review"] == serial["no review"] == []


@pytest.mark.parametrize(("away_for", "lost"), [
    (4, {"no metric": [], "no review": []}),
    (5, {"no metric": [], "no review": ["s0"]}),
    (7, {"no metric": [], "no review": ["s0"]}),
    (8, {"no metric": ["s1"], "no review": ["s0"]}),
    (100, {"no metric": ["s1", "s2", "s3", "s4"], "no review": ["s0"]}),
])
def test_an_outage_lets_at_most_one_metric_through_unreviewed(
        tmp_path, quick_validation, away_for, lost):
    """Four reviews are out when the API goes away. After a long outage the
    result is the one of the next test: later stages may not use the reviews
    they lost to get more metrics through unreviewed than before."""
    out, numbers = threading.Barrier(4), iter(range(1000))

    def before(kind, stage):
        if kind == "author" and stage != "s4":
            return
        number = next(numbers)
        if number < 4:
            out.wait(PATIENCE)
        if number < away_for:
            raise _api_error(529)

    assert _losses(generate_stage_metrics, _mission(tmp_path / "m", 5), before) == lost


@pytest.mark.parametrize("status", [400, 401, 408, 529])
def test_an_api_that_says_no_for_good_lets_one_metric_through_unreviewed(
        tmp_path, monkeypatch, quick_validation, status):
    """The credit runs out (400) or the key is revoked (401) between the
    first metrics and their reviews."""
    monkeypatch.setattr(mission_metrics, "_REVIEW_PAUSE_S", 0.0)

    def run(generate, name: str, at_once: int):
        out, gone = threading.Barrier(at_once), threading.Event()

        def before(kind, stage):
            if kind == "review" and not gone.is_set():
                out.wait(PATIENCE)
                gone.set()
            if gone.is_set():
                raise _api_error(status)

        return _losses(generate, _mission(tmp_path / name, 6), before)

    together = run(generate_stage_metrics, "a", 4)
    assert together == run(_one_after_another, "b", 1)
    assert together["no review"] == ["s0"]


def test_a_long_outage_one_stage_after_another(tmp_path, quick_validation):
    away = threading.Event()

    def before(kind, stage):
        if kind == "review":
            away.set()
        if away.is_set():
            raise _api_error(529)

    assert _losses(_one_after_another, _mission(tmp_path / "m", 5), before) == {
        "no metric": ["s1", "s2", "s3", "s4"], "no review": ["s0"]}


def test_an_outage_while_later_stages_still_wait_for_their_metric(
        tmp_path, quick_validation):
    """Their requests went out before the API went away, and the replies come
    when it is their turn. That makes them no less ahead of it."""
    away, out = threading.Event(), threading.Barrier(4)
    turn = {f"s{i}": threading.Event() for i in range(5)}

    def before(kind, stage):
        if not away.is_set():
            if (kind, stage) == ("author", "s0"):
                return
            out.wait(PATIENCE)
            if kind == "author":
                assert turn[stage].wait(PATIENCE)
                return
            away.set()
        raise _api_error(529)

    def on_event(event):
        if event["type"] == "stage_metric_gen_started":
            turn[event["stage"]].set()

    assert _losses(
        generate_stage_metrics, _mission(tmp_path / "m", 5), before,
        on_event=on_event,
    ) == {"no metric": ["s1", "s2", "s3", "s4"], "no review": ["s0"]}


def test_after_a_refusal_the_stages_take_turns(tmp_path, quick_validation):
    together, lock = threading.Barrier(4), threading.Lock()
    live = 0
    late_overlap = []

    def before(kind, stage):
        nonlocal live
        number = len(model.requests[stage])
        if number == 1:  # four first requests, all refused together
            together.wait(PATIENCE)
            raise _api_error(429, **{"retry-after": "0.01"})
        with lock:
            live += 1
            late_overlap.append(live)
        threading.Event().wait(0.01)
        with lock:
            live -= 1

    model = Model(before)
    report = generate_stage_metrics(_mission(tmp_path / "m", 4), client=model)

    assert len(report["generated"]) == 4
    assert set(late_overlap) == {1}
    # author (refused), author again, review: the refusal cost no attempt.
    assert [len(rows) for rows in model.requests.values()] == [3] * 4


@pytest.mark.parametrize(("error", "again", "wait"), [
    (_api_error(429, **{"retry-after": "75"}), True, 75.0),
    (_api_error(429, **{"retry-after": "86400"}), True, 120.0),
    (_api_error(429, **{"retry-after": "soon"}), True, 0.0),
    (_api_error(529), True, 0.0),
    (anthropic.APIConnectionError(request=httpx.Request("POST", "https://x")),
     True, 0.0),
    (anthropic.APITimeoutError(httpx.Request("POST", "https://x")), True, 0.0),
    (_api_error(400), False, 0.0),
    (ValueError("not the API"), False, 0.0),
])
def test_which_errors_are_worth_a_second_request(error, again, wait):
    assert mission_metrics._turned_away(error) is again
    assert mission_metrics._retry_after_s(error) == wait


@pytest.mark.parametrize("how", ["interrupt", "stage error"])
def test_a_stopped_pass_sends_and_writes_nothing_more(
        tmp_path, monkeypatch, quick_validation, how):
    """The caller stops while other stages still wait for a reply. It does
    not wait for the replies, and no stage goes on with one."""
    out, reply = threading.Barrier(4 + (how == "interrupt")), threading.Event()

    def before(kind, stage):
        if len(model.requests[stage]) == 1:
            out.wait(PATIENCE)
        if stage == "s0" and how == "stage error":
            raise _api_error(400)
        assert reply.wait(PATIENCE)

    def on_event(event):
        if how == "interrupt":
            out.wait(PATIENCE)
            raise KeyboardInterrupt

    def broken(*a):
        raise LookupError("not caught inside a stage")

    monkeypatch.setattr(mission_metrics, "_clear_stale_steering_metric", broken)
    model, mission = Model(before), _mission(tmp_path / "m", 6)
    with pytest.raises(
            KeyboardInterrupt if how == "interrupt" else LookupError):
        generate_stage_metrics(mission, client=model, on_event=on_event)
    assert not reply.is_set()
    files, requests = _files(mission), model.count

    reply.set()
    for thread in threading.enumerate():
        if thread.name == "stage-metrics":
            thread.join(PATIENCE)
            assert not thread.is_alive()
    assert set(model.requests) == {"s0", "s1", "s2", "s3"}
    assert model.count == requests
    assert _files(mission) == files
    assert _refs(mission) == [None] * 6
