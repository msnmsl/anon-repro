# -*- coding: utf-8 -*-
"""Resolve package-relative paths for the post-hoc re-analysis scripts.

Override with SUPP_ROOT if the package directory is renamed/moved.
"""
import os

def _find_root(start):
    d = start
    for _ in range(8):
        if os.path.isdir(os.path.join(d, "results")) and os.path.isdir(os.path.join(d, "features")):
            return d
        nd = os.path.dirname(d)
        if nd == d: break
        d = nd
    return os.path.dirname(os.path.dirname(start))

ROOT = os.environ.get("SUPP_ROOT", _find_root(os.path.dirname(os.path.abspath(__file__))))
DATA = os.environ.get("SUPP_DATA", os.path.join(ROOT, "external_data"))

def P(*parts):
    rel = "/".join(str(p).replace("\\", "/") for p in parts).lstrip("/")
    if rel.startswith("external/"):
        return os.path.join(DATA, *rel[len("external/"):].split("/"))
    return os.path.join(ROOT, *[s for s in rel.split("/") if s])
