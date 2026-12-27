"""On a CPU, simulator loops over mostly empty buffers stop at the last filled slot."""
from __future__ import annotations

import sys

import pytest

wp = pytest.importorskip("warp")

from sculptor.adapters import _mjlab_runner  # noqa: E402
from sculptor.adapters._filled_slots import (  # noqa: E402
    install_filled_slots,
    slot_guard,
)

WORLDS, SLOTS = 3, 50


@wp.kernel
def guarded(count_in: wp.array[int], values_in: wp.array2d[float],
            total_out: wp.array[float]):
    worldid, slot = wp.tid()
    if slot >= count_in[worldid]:
        return
    total_out[worldid] += values_in[worldid, slot]


@wp.kernel
def guarded_through_local(count_in: wp.array[int], values_in: wp.array2d[float],
                          total_out: wp.array[float]):
    worldid, slot = wp.tid()
    count = count_in[worldid]
    if slot >= count:
        return
    total_out[worldid] += values_in[worldid, slot]


@wp.func
def _read(count_in: wp.array[int], worldid: int) -> float:
    return float(count_in[worldid])


@wp.kernel
def guarded_with_reading_helper(
        count_in: wp.array[int], values_in: wp.array2d[float],
        total_out: wp.array[float]):
    worldid, slot = wp.tid()
    if slot >= count_in[worldid]:
        return
    total_out[worldid] += values_in[worldid, slot] * _read(count_in, worldid)


@wp.kernel
def writes_before_guard(count_in: wp.array[int], values_in: wp.array2d[float],
                        total_out: wp.array[float]):
    worldid, slot = wp.tid()
    total_out[worldid] += values_in[worldid, slot]
    if slot >= count_in[worldid]:
        return


@wp.kernel
def calls_before_guard(count_in: wp.array[int], values_in: wp.array2d[float],
                       total_out: wp.array[float]):
    worldid, slot = wp.tid()
    before = wp.atomic_add(total_out, worldid, values_in[worldid, slot])
    if slot >= count_in[worldid]:
        return


@wp.kernel
def without_guard(count_in: wp.array[int], values_in: wp.array2d[float],
                  total_out: wp.array[float]):
    worldid, slot = wp.tid()
    if slot < count_in[worldid]:
        total_out[worldid] += values_in[worldid, slot]
    else:
        total_out[worldid] += 1.0


@wp.kernel
def guard_that_writes(count_in: wp.array[int], values_in: wp.array2d[float],
                      total_out: wp.array[float]):
    worldid, slot = wp.tid()
    if slot >= count_in[worldid]:
        total_out[worldid] += 1.0
        return
    total_out[worldid] += values_in[worldid, slot]


@wp.kernel
def moved_index(count_in: wp.array[int], values_in: wp.array2d[float],
                total_out: wp.array[float]):
    worldid, slot = wp.tid()
    slot = 49 - slot
    if slot >= count_in[worldid]:
        return
    total_out[worldid] += values_in[worldid, slot]


@wp.kernel
def writes_its_counter(count_in: wp.array[int], values_in: wp.array2d[float],
                       total_out: wp.array[float]):
    worldid, slot = wp.tid()
    if slot >= count_in[worldid]:
        return
    wp.atomic_add(count_in, worldid, 1)
    total_out[worldid] += values_in[worldid, slot]


@wp.func
def _grow(count: wp.array[int], worldid: int) -> int:
    return wp.atomic_add(count, worldid, 1)


@wp.kernel
def writes_its_counter_in_a_helper(
        count_in: wp.array[int], values_in: wp.array2d[float],
        total_out: wp.array[float]):
    worldid, slot = wp.tid()
    if slot >= count_in[worldid]:
        return
    grown = _grow(count_in, worldid)
    total_out[worldid] += values_in[worldid, slot]


@wp.kernel
def writes_a_second_counter(count_in: wp.array[int], count_out: wp.array[int]):
    worldid, slot = wp.tid()
    if slot >= count_in[worldid]:
        return
    count_out[worldid] += 1


@pytest.fixture
def launched(monkeypatch):
    """Install the change over a spy; yields the size of every real launch."""
    wp.init()
    sizes: list[tuple[int, ...]] = []
    real = wp.launch

    def spy(kernel, dim, *args, **kwargs):
        sizes.append((dim,) if isinstance(dim, int) else tuple(dim))
        return real(kernel, dim, *args, **kwargs)

    monkeypatch.setattr(wp, "launch", spy)
    install_filled_slots("cpu")
    return sizes


def _inputs(counts=(4, 0, 7)):
    values = [[1.0 + 0.1 * w * s for s in range(SLOTS)] for w in range(WORLDS)]
    return (wp.array(list(counts), dtype=int, device="cpu"),
            wp.array(values, dtype=float, device="cpu"),
            wp.zeros(WORLDS, dtype=float, device="cpu"))


def _run(kernel, launch, counts=(4, 0, 7), **kwargs):
    count, values, total = _inputs(counts)
    result = launch(kernel, dim=(WORLDS, SLOTS), inputs=[count, values],
                    outputs=[total], **kwargs)
    return total.numpy().tolist(), count.numpy().tolist(), result


@pytest.mark.parametrize("kernel", [
    guarded, guarded_through_local, guarded_with_reading_helper])
def test_guarded_loop_stops_at_the_last_filled_slot(launched, kernel) -> None:
    short = _run(kernel, wp.launch)
    assert launched == [(WORLDS, 7)]
    assert short == _run(kernel, wp._src.context.launch)


@pytest.mark.parametrize("counts, slots", [((0, 0, 0), 1), ((4, 90, 7), SLOTS)])
def test_empty_and_overflowing_buffers(launched, counts, slots) -> None:
    short = _run(guarded, wp.launch, counts)
    assert launched == [(WORLDS, slots)]
    assert short == _run(guarded, wp._src.context.launch, counts)


@pytest.mark.parametrize("kernel", [
    writes_before_guard, calls_before_guard, without_guard, guard_that_writes,
    moved_index, writes_its_counter, writes_its_counter_in_a_helper])
def test_unproven_kernel_is_launched_in_full(launched, kernel) -> None:
    result = _run(kernel, wp.launch)
    assert slot_guard(kernel) is None
    assert launched == [(WORLDS, SLOTS)]
    assert result == _run(kernel, wp._src.context.launch)


@pytest.mark.parametrize("view", [slice(None), slice(1, 2)])
def test_counter_that_is_also_an_output_is_launched_in_full(launched, view) -> None:
    count = wp.array([4, 0, 7], dtype=int, device="cpu")
    dim = (count[view].shape[0], SLOTS)
    wp.launch(writes_a_second_counter, dim=dim, inputs=[count[view]], outputs=[count])
    assert launched == [dim]


def test_counter_beside_an_unrelated_output_is_shortened(launched) -> None:
    counts = wp.array([4, 0, 7, 0, 0, 0], dtype=int, device="cpu")
    wp.launch(writes_a_second_counter, dim=(WORLDS, SLOTS), inputs=[counts[:3]],
              outputs=[counts[3:]])
    assert launched == [(WORLDS, 7)]
    assert counts.numpy().tolist() == [4, 0, 7, 4, 0, 7]


def test_special_launches_are_full_size(launched) -> None:
    *_, command = _run(guarded, wp.launch, record_cmd=True)
    assert command.bounds.size == WORLDS * SLOTS
    _run(guarded, wp.launch, adjoint=False)
    with wp.Tape():
        _run(guarded, wp.launch)
    count, values, total = _inputs()
    wp.launch(guarded, WORLDS, [count, values], [total])  # one axis where two are read
    assert launched == [(WORLDS, SLOTS)] * 3 + [(WORLDS,)]


def test_errors_are_warps_own(launched) -> None:
    with pytest.raises(RuntimeError, match="passed 1 arguments but kernel requires 3"):
        wp.launch(guarded, dim=(WORLDS, SLOTS), inputs=[None])


def test_install_is_cpu_only_and_happens_once(monkeypatch) -> None:
    # A stand-in: an earlier test of the runner may have installed it already.
    monkeypatch.setattr(wp, "launch", lambda *args, **kwargs: None)
    before = wp.launch
    install_filled_slots("cuda:0")
    assert wp.launch is before
    install_filled_slots("cpu")
    installed = wp.launch
    install_filled_slots("cpu")
    assert installed is wp.launch is not before


@pytest.mark.parametrize("mode", ["train", "rollout"])
def test_runner_installs_before_the_environment_is_built(
        monkeypatch, tmp_path, mode) -> None:
    module = pytest.importorskip("mjlab.envs.manager_based_rl_env")
    monkeypatch.setattr(wp, "launch", wp.launch)
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"")

    class Built(Exception):
        pass

    def build(*_args, **_kwargs):
        raise Built(getattr(wp.launch, "stops_at_filled_slots", False))

    monkeypatch.setattr(module, "ManagerBasedRlEnv", build)
    monkeypatch.setattr(sys, "argv", [
        "_mjlab_runner", mode, "--task-id", "Mjlab-Velocity-Flat-Unitree-G1",
        "--device", "cpu", "--output-dir", str(tmp_path),
        *(["--checkpoint-path", str(checkpoint)] if mode == "rollout" else []),
    ])
    with pytest.raises(Built, match="True"):
        _mjlab_runner.main()


def test_costly_simulator_loops_are_still_recognised() -> None:
    """A library update that rewrites these guards would silently lose the gain."""
    pytest.importorskip("mujoco_warp")
    from mujoco_warp._src import constraint, sensor, solver

    guards = {
        kernel.key: (slot_guard(kernel) or (None,))[0] for kernel in (
            sensor._contact_match, constraint._contact_pyramidal,
            solver.linesearch_jaref, solver._JTDAJ_sparse,
            solver.update_constraint_init_qfrc_constraint_sparse,
            solver.update_gradient_h_incremental_sparse,
            solver.linesearch_jv_fused(True, 43, 43),
            solver.solve_init_jaref(True, 43, 43),
            solver.update_constraint_efc(True),
        )
    }
    assert guards.pop("_contact_pyramidal") == 0
    assert set(guards.values()) == {1}, guards
