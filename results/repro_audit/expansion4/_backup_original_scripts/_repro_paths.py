# -*- coding: utf-8 -*-
"""Locate the package root from any of the scripts in this directory.

The root is the first ancestor (or self) holding both `results/` and
`features/`, i.e. the supplement as distributed. When the scripts are run from
the working copy, `<repo>/icml2027_supplement` is found the same way. Override
with SUPP_ROOT.
"""
from __future__ import annotations

import os


def _find_root(start: str) -> str:
    d = os.path.abspath(start)
    for _ in range(8):
        if os.path.isdir(os.path.join(d, "results")) and \
                os.path.isdir(os.path.join(d, "features")):
            return d
        parent = os.path.dirname(d)
        if parent == d:
            break
        d = parent
    # working-copy layout: <repo>/code/repro_audit/ -> <repo>/icml2027_supplement
    repo = os.path.dirname(os.path.dirname(os.path.abspath(start)))
    cand = os.path.join(repo, "icml2027_supplement")
    return cand if os.path.isdir(cand) else repo


ROOT = os.environ.get("SUPP_ROOT", _find_root(os.path.dirname(os.path.abspath(__file__))))


def P(*parts: str) -> str:
    return os.path.join(ROOT, *[str(p).replace("\\", "/").strip("/") for p in parts])


def public_csv_dir() -> str:
    """The seven public CSVs, shipped under code/nammd_exp/w3/data/."""
    for cand in (P("code", "nammd_exp", "w3", "data"),
                 os.path.join(os.path.dirname(ROOT), "nammd_exp", "w3", "data")):
        if os.path.isdir(cand):
            return cand
    return P("code", "nammd_exp", "w3", "data")


OUT = P("results", "repro_audit")
