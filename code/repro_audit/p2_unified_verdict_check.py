# -*- coding: utf-8 -*-
"""Review6 P2 Task A/B: unified-verdict empirical confirmation + post-hoc split.

One verdict() implementation (byte-identical in the public M1 script and in the
slag-null script) is applied to both zero-drift domains; archived rates are
checked row by row.  The public raw per-cell CSV lives in the restricted
slag_manuscript bundle and is NOT shipped, so the public side is confirmed at
the archived verdict-component / pair-rule level; the slag side is recomputed
end to end from raw per-cell rows with the VERY SAME function object.

Outputs (results/repro_audit/):
  unified_verdict_check.json, unified_verdict_pairs.csv,
  verdict_condition_map.csv, floor_decomposition.json
Run: python code/repro_audit/p2_unified_verdict_check.py
"""
import ast
import hashlib
import json
import os
import re

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
SUPP = os.path.normpath(os.path.join(HERE, "..", ".."))
RES = os.path.join(SUPP, "results", "repro_audit")
PUB_OUT = os.path.join(SUPP, "results", "nammd_exp", "w1_20261030")
SLAG_RAW = os.path.join(SUPP, "results", "nammd_exp", "slag_domain_20261030",
                        "slag_percell.csv")

SRC = {
    "m1_public": os.path.join(SUPP, "code", "nammd_exp", "w1", "m1_noise_floor.py"),
    "m1_copy_in_audit": os.path.join(HERE, "m1_noise_floor_verdict_source.py"),
    "slag_audit": os.path.join(HERE, "p2_slag_null.py"),
    "slag_pkg": os.path.join(HERE, "p2_slag_null_pkg.py"),
}
H_TAU = 0.10
T_SUM = float(stats.t.ppf(0.975, 4) + stats.t.ppf(0.80, 4))


# ---------- 1. byte-level comparison of verdict() and its constants ---------
def extract_function(src, name):
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            seg = ast.get_source_segment(src, node)
            return seg, hashlib.sha256(seg.encode("utf-8")).hexdigest()
    raise AssertionError("missing function " + name)


sources, hashes, pair_rules, consts = {}, {}, {}, {}
for key, path in SRC.items():
    txt = open(path, encoding="utf-8").read()
    sources[key] = txt
    seg, h = extract_function(txt, "verdict")
    hashes[key] = h
    consts[key] = {
        "H_TAU": re.findall(r"^H_TAU\s*=\s*(.+)$", txt, re.M)[0],
        "T_SUM": re.findall(r"^T_SUM\s*=\s*(.+)$", txt, re.M)[0],
        "C4_3": re.findall(r"^C4_3\s*=\s*(.+)$", txt, re.M)[0],
    }
    m = re.search(r"keep_best=(.*?),\s*keep_band=(.*?),\s*keep_tau=(.*?)\)\)\s*$",
                  txt, re.S | re.M)
    pair_rules[key] = [x.strip().replace("\n", " ") for x in m.groups()]
    assert 'A["keep_all"] = A[["keep_best", "keep_band", "keep_tau"]].all(axis=1)' in txt
identical = all(h == hashes["m1_public"] for h in hashes.values())
assert identical, "verdict() is not byte-identical across scripts"

# single canonical function object, taken verbatim from the PUBLIC M1 source
ns = {"np": np, "stats": stats, "T_SUM": T_SUM}
exec(sources["m1_public"][sources["m1_public"].index("def verdict(cell):"):
                          sources["m1_public"].index("\ndef main():")], ns)
verdict = ns["verdict"]


# ---------- 2. slag: recompute end-to-end with the ONE verdict function ------
raw = pd.read_csv(SLAG_RAW, encoding="utf-8-sig")
V = {}
for (ds, n, s), sub in raw.groupby(["dataset", "n", "sub_seed"]):
    V[(ds, int(n), int(s))] = verdict(sub)
max_n = max(k[1] for k in V)
rows = []
for n in sorted({k[1] for k in V if k[1] < max_n}):
    for s1, s2 in ((0, 1), (0, 2), (1, 2)):
        v1, v2 = V[("slag", n, s1)], V[("slag", n, s2)]
        rows.append(dict(dataset="slag", n=n, pair=f"{s1}{s2}",
                         keep_best=v1["best"] == v2["best"],
                         keep_band=abs(v1["band"] - v2["band"]) <= 1,
                         keep_tau=abs(v1["tau"] - v2["tau"]) <= H_TAU))
slag_new = pd.DataFrame(rows)
slag_new["keep_all"] = slag_new[["keep_best", "keep_band", "keep_tau"]].all(axis=1)
arch = json.load(open(os.path.join(RES, "slag_null.json"), encoding="utf-8"))
slag_arch = pd.DataFrame(arch["pairs"])
mg = slag_new.merge(slag_arch, on=["dataset", "n", "pair"], suffixes=("_new", "_arch"),
                    validate="one_to_one")
assert len(mg) == len(slag_new) == len(slag_arch)
row_match = {c: bool((mg[c + "_new"] == mg[c + "_arch"]).all())
             for c in ("keep_best", "keep_band", "keep_tau", "keep_all")}
assert all(row_match.values()), row_match


# ---------- 3. public: archived components recombined by the same rule ------
pub = pd.read_csv(os.path.join(PUB_OUT, "m1_noise_floor_pairs.csv"))
pub_re = pub[["keep_best", "keep_band", "keep_tau"]].copy()
pub_re["keep_all"] = pub_re.all(axis=1)
pub_match = bool((pub_re.keep_all == pub.keep_all).all())
assert pub_match

out_pairs = pd.concat([
    slag_new.assign(source="recomputed_from_raw_percell_by_shared_verdict",
                    archive_row_match=row_match["keep_all"]),
    pub_re.assign(dataset=pub["dataset"], n=pub["n"], pair=pub["pair"],
                  source="archived_components_recombined_by_shared_pair_rule",
                  archive_row_match=pub_match),
], ignore_index=True)
out_pairs = out_pairs[["dataset", "n", "pair", "keep_best", "keep_band", "keep_tau",
                      "keep_all", "source", "archive_row_match"]]
out_pairs.to_csv(os.path.join(RES, "unified_verdict_pairs.csv"), index=False)


# ---------- 4. compact condition map ---------------------------------------
cond_map = pd.DataFrame([
    dict(condition="keep_best",
         definition="best model = argmin of mean mae_sd over folds (piv.mean().idxmin()); "
                    "kept iff the two sub-seed cells return the same model id",
         public_threshold="exact equality of model id; no numeric tolerance",
         slag_threshold="exact equality of model id; no numeric tolerance",
         same_definition="yes", same_threshold="yes"),
    dict(condition="keep_band",
         definition="band = 1 + #{non-best models with |t| <= t_.975,df=len(piv)-1}; "
                    "kept iff |band_1 - band_2| <= 1",
         public_threshold="|delta band| <= 1", slag_threshold="|delta band| <= 1",
         same_definition="yes", same_threshold="yes"),
    dict(condition="keep_tau",
         definition="tau = mean Kendall tau between fold-wise rank vectors; "
                    "kept iff |tau_1 - tau_2| <= H_TAU",
         public_threshold="H_TAU = 0.10", slag_threshold="H_TAU = 0.10",
         same_definition="yes", same_threshold="yes"),
    dict(condition="keep_all",
         definition="conjunction of keep_best, keep_band, keep_tau",
         public_threshold="all three True", slag_threshold="all three True",
         same_definition="yes", same_threshold="yes"),
])
cond_map.to_csv(os.path.join(RES, "verdict_condition_map.csv"), index=False)


# ---------- 5. Task B: model-based post-hoc two-channel split ----------------
def decomposition(cells):
    d = pd.DataFrame(cells)
    for c in ("p_best", "p_band", "p_tau", "p_joint"):
        d[c] = d[c].astype(float)
    eps = 1e-12
    # log-additive attribution: -log p_joint = -log p_best - log(p_band*p_tau)
    L = float(np.mean(-np.log(d.p_joint.clip(lower=eps))))
    Lsep = float(np.mean(-np.log(d.p_best.clip(lower=eps))))
    Lnoise = float(np.mean(-np.log((d.p_band * d.p_tau).clip(lower=eps))))
    return {
        "n_cells": int(len(d)),
        "mean_d12": float(d.d12.mean()),
        "mean_sigma_n": float(d.sigma_n.mean()),
        "mean_sigma_tau": float(d.sigma_tau.mean()),
        "q_best": float(d.p_best.mean()),
        "q_band": float(d.p_band.mean()),
        "q_tau": float(d.p_tau.mean()),
        "q_joint_closed_form": float(d.p_joint.mean()),
        "log_loss_total": L,
        "log_loss_separation": Lsep,
        "log_loss_split_noise": Lnoise,
        "share_separation": Lsep / L,
        "share_split_noise": Lnoise / L,
        "cells": d.to_dict("records"),
    }


pub_cells = pd.read_csv(os.path.join(PUB_OUT, "m1_noise_floor_cells.csv"))
# verify the archived closed form obeys the same H_TAU on both sides
pbest_chk = stats.norm.cdf(pub_cells.d12 / (np.sqrt(2) * pub_cells.sigma_n))
ptau_chk = 2 * stats.norm.cdf(H_TAU / (np.sqrt(2) * pub_cells.sigma_tau)) - 1
cell_formula_ok = bool(np.allclose(pbest_chk, pub_cells.p_best) and
                       np.allclose(ptau_chk, pub_cells.p_tau) and
                       np.allclose(pub_cells.p_best * pub_cells.p_band * pub_cells.p_tau,
                                   pub_cells.p_joint))
sc = pd.DataFrame(arch["cell_pred"])
slag_formula_ok = bool(np.allclose(
    stats.norm.cdf(sc.d12 / (np.sqrt(2) * sc.sigma_n)), sc.p_best) and
    np.allclose(2 * stats.norm.cdf(H_TAU / (np.sqrt(2) * sc.sigma_tau)) - 1, sc.p_tau) and
    np.allclose(sc.p_best * sc.p_band * sc.p_tau, sc.p_joint))
assert cell_formula_ok and slag_formula_ok

dp = decomposition(pub_cells)
ds = decomposition(sc)
emp_pub = float(pub.keep_all.mean())
emp_slag = float(slag_new.keep_all.mean())
for dec, emp in ((dp, emp_pub), (ds, emp_slag)):
    gap = 1.0 - emp
    dec["empirical_joint"] = emp
    dec["empirical_shortfall"] = gap
    dec["exploratory_shortfall_separation"] = gap * dec["share_separation"]
    dec["exploratory_shortfall_split_noise"] = gap * dec["share_split_noise"]

decomp = {
    "status": "model-based post-hoc decomposition, NOT a new experiment",
    "model": "P(keep_best)=Phi(delta12/(sqrt2*sigma_n)); "
             "P(keep_tau)=2Phi(H_TAU/(sqrt2*sigma_tau,n))-1; "
             "P(keep_band) empirical; P(keep_all)~=product",
    "H_TAU": H_TAU,
    "closed_form_recomputed_matches_archived": {"public": cell_formula_ok,
                                                "slag": slag_formula_ok},
    "public": dp, "slag": ds,
}
json.dump(decomp, open(os.path.join(RES, "floor_decomposition.json"), "w",
                       encoding="utf-8"), indent=2, ensure_ascii=False)

check = {
    "verdict_source_sha256": hashes,
    "verdict_byte_identical_across_all_four_copies": identical,
    "constants_extracted": consts,
    "pair_rule_expressions": pair_rules,
    "constants_used_here": {"H_TAU": H_TAU, "T_SUM": T_SUM, "C4_3": 0.8862},
    "public": {
        "raw_percell_available_in_workspace": False,
        "raw_path_in_m1_script": "external/slag_manuscript/_data/crossdomain_out/sweep_percell.csv",
        "confirmation_level": "archived verdict components recombined with the shared pair rule",
        "n_pairs": int(len(pub)), "kept": int(pub.keep_all.sum()),
        "joint": emp_pub, "component_recombination_match": pub_match,
        "component_rates": {c: float(pub[c].mean())
                            for c in ("keep_best", "keep_band", "keep_tau")},
    },
    "slag": {
        "raw_percell_available_in_workspace": True,
        "confirmation_level": "end-to-end recompute from raw per-cell rows",
        "n_cells": int(len({k[1] for k in V if k[1] < max_n})),
        "n_pairs": int(len(slag_new)), "kept": int(slag_new.keep_all.sum()),
        "joint": emp_slag, "archived_row_match": row_match,
        "component_rates": {c: float(slag_new[c].mean())
                            for c in ("keep_best", "keep_band", "keep_tau")},
    },
    "difference_slag_minus_public": emp_slag - emp_pub,
}
json.dump(check, open(os.path.join(RES, "unified_verdict_check.json"), "w",
                      encoding="utf-8"), indent=2, ensure_ascii=False)

print("verdict sha256 identical across 4 copies:", identical, hashes["m1_public"])
print("public: %d/%d=%.4f component rule match=%s" %
      (pub.keep_all.sum(), len(pub), emp_pub, pub_match))
print("slag:   %d/%d=%.4f archived row match=%s" %
      (slag_new.keep_all.sum(), len(slag_new), emp_slag, row_match))
print("post-hoc shares (public): separation=%.3f split-noise=%.3f" %
      (dp["share_separation"], dp["share_split_noise"]))
print("post-hoc shares (slag):   separation=%.3f split-noise=%.3f" %
      (ds["share_separation"], ds["share_split_noise"]))
print("wrote 4 files into", RES)
