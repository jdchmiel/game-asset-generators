#!/usr/bin/env python3
"""Gate for --size / --count: does a requested size actually reach the graph?

--size has to move two things. The latent size decides what the sampler draws,
but the graph's own resize nodes decide what lands on disk, and a workflow can
have both. Patching only the latent is the failure this gate is written
against: the PNG comes back at the node's hard-coded size and the caller has no
way to tell. So for every workflow we assert that after apply_size() no
size-bearing node is left at its file default.

--count is checked for the one thing that silently loses work: two variants
writing the same filename.

Usage:
    uv run scripts/check_size.py
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import generate_asset as ga  # noqa: E402

FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILURES.append(name)


def test_parse_size() -> None:
    print("parse_size")
    check("256x256 -> (256, 256)", ga.parse_size("256x256") == (256, 256))
    check("512X256 is case-insensitive", ga.parse_size("512X256") == (512, 256))
    check("256*256 accepted", ga.parse_size("256*256") == (256, 256))
    check("'512 256' accepted", ga.parse_size("512 256") == (512, 256))
    check("non-multiple rounds up", ga.parse_size("300x300") == (320, 320),
          f"got {ga.parse_size('300x300')}")
    check("64 is the floor", ga.parse_size("64x64") == (64, 64))

    for bad in ("512", "512x", "x512", "512x256x128", "abc", "0x64", "32x32"):
        try:
            ga.parse_size(bad)
        except ValueError:
            check(f"rejects {bad!r}", True)
        else:
            check(f"rejects {bad!r}", False, "accepted")

    for bad in ("4096x64", "64x4096"):
        try:
            ga.parse_size(bad)
        except ValueError as e:
            check(f"rejects {bad!r}", "capped" in str(e), str(e))
        else:
            check(f"rejects {bad!r}", False, "accepted")


def test_apply_size() -> None:
    print("apply_size")
    want = (320, 192)
    for name in sorted(ga.list_workflows()):
        workflow, meta = ga.load_workflow(name)
        latent, resized = ga.apply_size(workflow, meta, *want)

        nodes_ok = True
        sizes = []
        for node_id, (wk, hk) in ga.RESIZE_NODES.items():
            for nid, node in workflow.items():
                if not isinstance(node, dict) or node.get("class_type") != node_id:
                    continue
                got = (node["inputs"].get(wk), node["inputs"].get(hk))
                sizes.append(f"{node_id}@{nid}={got[0]}x{got[1]}")
                if got != want:
                    nodes_ok = False

        latent_ok = latent is not None and (
            workflow[latent]["inputs"]["width"],
            workflow[latent]["inputs"]["height"]) == want
        has_latent = "latent_node" in meta

        detail = ", ".join(sizes) if sizes else "no resize nodes"
        if has_latent:
            detail = f"latent {want[0]}x{want[1]}" + (", " + detail if sizes else "")
        check(f"{name}: resize nodes patched", nodes_ok, detail)
        check(f"{name}: latent {'present' if has_latent else 'absent'}",
              latent_ok if has_latent else latent is None,
              "" if has_latent else "size comes from the input image")


def test_only_size_nodes_move() -> None:
    """apply_size must not disturb any other node in the graph."""
    print("blast radius")
    for name in sorted(ga.list_workflows()):
        workflow, meta = ga.load_workflow(name)
        before = {nid: dict(node.get("inputs", {}))
                  for nid, node in workflow.items() if isinstance(node, dict)}
        latent, resized = ga.apply_size(workflow, meta, *ga.parse_size("64x64"))
        after = {nid: dict(node.get("inputs", {}))
                 for nid, node in workflow.items() if isinstance(node, dict)}
        changed = [nid for nid in before if before[nid] != after[nid]]
        expected = {r.split(":")[0] for r in resized} | ({latent} if latent else set())
        check(f"{name}: only size-bearing nodes move", set(changed) == expected,
              f"changed={sorted(changed)}")


def test_presets_follow_size() -> None:
    """A 256x256 request should still have presets at or below its size."""
    print("presets")
    small = [(w, h) for w, h in ga.RESOLUTION_PRESETS if max(w, h) <= 256]
    check("presets exist for a 256px generation", bool(small), str(small))


def test_variant_names_are_distinct() -> None:
    """--count must not let one variant overwrite the previous one."""
    print("variant naming")
    ts = "20260101_000000"
    safe = "test"
    names = [ga.output_stem(ts, safe, v) + "_original.png"
             for v in (0, 1, 2, 3, 4)]
    check("5 variants give 5 distinct names", len(set(names)) == 5, ", ".join(names[:3]))
    check("single run keeps the old name", names[0] == f"{ts}_{safe}_original.png")


def main() -> int:
    test_parse_size()
    test_apply_size()
    test_only_size_nodes_move()
    test_presets_follow_size()
    test_variant_names_are_distinct()

    print()
    if FAILURES:
        print(f"FAIL: {len(FAILURES)} check(s) failed:")
        for f in FAILURES:
            print(f"  - {f}")
        return 1
    print("PASS: --size reaches every size-bearing node, --count cannot collide")
    return 0


if __name__ == "__main__":
    sys.exit(main())
