"""On a CPU, stop a simulator loop at the last filled slot.

mujoco_warp launches many kernels over every constraint or contact slot of a
buffer, and each thread leaves at once when its slot is not filled::

    worldid, efcid = wp.tid()
    if efcid >= nefc_in[worldid]:
        return

Authored worlds have large, mostly empty buffers, so a CPU spends most of a
physics step on those returns. The count can be read before the launch, so the
launch can end at the last filled slot. Only threads that would have returned
without writing are skipped: results stay bit-identical, no buffer shrinks.

There is no list of kernels. The guard is proven from the syntax tree that
warp compiles; a kernel without that proof is launched exactly as before.
"""

from __future__ import annotations

import ast
from functools import lru_cache
from typing import Any


@lru_cache(maxsize=None)
def slot_guard(kernel: Any) -> tuple[int, int, int] | None:
    """(guarded loop axis, number of axes, argument index of the counter), or
    None unless the kernel provably does nothing before its guard."""
    from warp._src.types import array, matches_array_class, type_is_value

    for kind in (arg.type for arg in kernel.adj.args):
        if not type_is_value(
                kind.dtype if matches_array_class(kind, array) else kind):
            return None  # a struct could hide a second way to the counter
    function = kernel.adj.tree.body[0]
    labels = [arg.label for arg in kernel.adj.args]
    axes: list[str] = []
    counts: dict[str, str] = {}  # local variable -> array it was read from

    def array_read(node: ast.AST) -> str | None:
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            return node.value.id if node.value.id in labels else None
        return counts.get(node.id) if isinstance(node, ast.Name) else None

    for node in function.body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue  # docstring
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            names = target.elts if isinstance(target, ast.Tuple) else [target]
            if not all(isinstance(name, ast.Name) for name in names):
                return None  # writes to an array
            locals_ = [name.id for name in names]
            if not axes and ast.unparse(node.value) == "wp.tid()":
                axes = locals_
            elif _calls(node.value) or {*locals_} & {*axes, *labels, *counts}:
                return None
            elif array_read(node.value) and len(locals_) == 1:
                counts[locals_[0]] = array_read(node.value)
            continue
        if (not isinstance(node, ast.If) or node.orelse or _calls(node.test)
                or [ast.unparse(line) for line in node.body] != ["return"]):
            return None  # not a plain early return
        test = node.test
        if (isinstance(test, ast.Compare) and isinstance(test.ops[0], ast.GtE)
                and len(test.ops) == 1 and isinstance(test.left, ast.Name)
                and test.left.id in axes):
            counter = array_read(test.comparators[0])
            if counter and _only_read(function, counter, kernel.func):
                return axes.index(test.left.id), len(axes), labels.index(counter)
    return None


def _calls(node: ast.AST) -> bool:
    return any(isinstance(n, ast.Call) for n in ast.walk(node))


def _only_read(function: ast.AST, array: str, python_function: Any) -> bool:
    """Every use of ``array`` reads one element, also in the helpers it is passed to."""
    def is_array(node: ast.AST) -> bool:
        return isinstance(node, ast.Name) and node.id == array

    uses = reads = 0
    for node in ast.walk(function):
        uses += is_array(node)
        if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
            reads += is_array(node.value)
        elif isinstance(node, ast.Call) and any(map(is_array, node.args)):
            helper = python_function.__globals__
            for part in ast.unparse(node.func).split("."):
                helper = (helper.get(part) if isinstance(helper, dict)
                          else getattr(helper, part, None))
            if (len(getattr(helper, "user_overloads", ())) != 1
                    or any(isinstance(arg, ast.Starred) for arg in node.args)):
                return False  # a warp built-in such as atomic_add, or unclear
            reads += sum(
                is_array(arg) and _only_read(
                    helper.adj.tree.body[0], parameter.label, helper.func)
                for arg, parameter in zip(node.args, helper.adj.args))
    return uses == reads


def _filled_dim(kernel: Any, dim: Any, inputs: Any, outputs: Any) -> Any:
    """``dim`` cut at the largest count; ``dim`` itself when in any doubt."""
    import warp as wp
    from warp._src.context import runtime

    guard = slot_guard(kernel)
    if guard is None or runtime.tape is not None or not all(
            isinstance(args, (list, tuple)) for args in (inputs, outputs)):
        return dim
    axis, axes, index = guard
    size = [dim] if isinstance(dim, int) else list(dim)
    args = [*inputs, *outputs]
    counter = args.pop(index)
    if (len(size) != axes or counter.ndim != 1 or not counter.size
            or not counter.device.is_cpu or counter.device.is_capturing):
        return dim
    for other in args:  # the kernel may write its counter under another name
        if (isinstance(other, wp.array) and other.ptr
                and other.ptr < counter.ptr + counter.capacity
                and counter.ptr < other.ptr + other.capacity):
            return dim
    size[axis] = min(size[axis], max(1, int(counter.numpy().max())))
    return size


def install_filled_slots(device: Any) -> None:
    """Make the warp launches of this process stop at the last filled slot.

    Does nothing unless ``device`` is the CPU: a graphics card runs a recorded
    graph, which cannot depend on a count.
    """
    import warp as wp

    full_launch = wp.launch
    if (not str(device).startswith("cpu")
            or getattr(full_launch, "stops_at_filled_slots", False)):
        return

    def launch(kernel, dim, inputs=(), outputs=(), *args, **kwargs):
        if not args and not kwargs:  # record_cmd, adjoint, stream, ...: as before
            try:
                dim = _filled_dim(kernel, dim, inputs, outputs)
            except Exception:  # noqa: BLE001 - in any doubt the full launch
                pass
        return full_launch(kernel, dim, inputs, outputs, *args, **kwargs)

    launch.stops_at_filled_slots = True
    wp.launch = launch
