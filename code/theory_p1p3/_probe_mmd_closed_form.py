# -*- coding: utf-8 -*-
"""Feasibility probe 2: does the linear-kernel limit recover DEFF exactly?

For h(z,z') = <z,z'> the two-sample MMD V-statistic reduces to ||mean_A-mean_B||^2.
Under the equicorrelated model its variance ratio must equal DEFF if the
framework is consistent with the t-test result in the k=1 / rho->1 limits.
We compute the exact ratio analytically and compare with Monte Carlo.

Also tests a Gaussian-kernel closed form candidate based on the Hoeffding
decomposition: Var_ratio = 1 + (k-1) * rho^2 * c(sigma,d), i.e. group effects
contribute through rho^2 (since both members of a pair must carry the effect),
unlike the mean-difference case where rho enters linearly.
"""
import numpy as np, os
HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.RandomState(20261120)
R = 600

# ---------- linear kernel: exact ----------
# z_gi = sqrt(rho) b_g + sqrt(1-rho) e_gi, d dims
# mean over arm of G/2 groups x k rows:
# Var(<w, mean_A>) = (1/G)*[ rho * <w,b-var> ...] -> DEFF/G for any direction w.
# Hence Var(||mean_A - mean_B||^2) ratio = DEFF^2 for the squared norm,
# and DEFF for the norm.  We verify with MC on one projection.
for G, k in [(12, 5), (40, 10)]:
    for rho in [0.0, 0.3, 0.5, 0.7]:
        vg, vi = [], []
        for _ in range(R):
            b = rng.normal(size=(G, 3)); e = rng.normal(size=(G, k, 3))
            Z = np.sqrt(rho)*b[:,None,:] + np.sqrt(1-rho)*e
            o = rng.permutation(G); half=G//2
            A = Z[o[:half]].reshape(-1,3); B=Z[o[half:]].reshape(-1,3)
            vg.append((A[:,0].mean()-B[:,0].mean())**2)
            Zi = rng.normal(size=(G*k,3))
            vi.append((Zi[:half*k,0].mean()-Zi[half*k:,0].mean())**2)
        ratio = np.var(vg,ddof=1)/np.var(vi,ddof=1)
        deff = 1+(k-1)*rho
        print(f"linear G={G:2d} k={k:2d} rho={rho:.1f} "
              f"ratio={ratio:6.3f} DEFF={deff:5.2f} DEFF^2={deff**2:6.3f}")

print()
# ---------- RBF: test rho^2 scaling vs rho scaling ----------
# Fit Var_ratio = 1 + c(k,sigma) * rho^q by log-log on the probe grid.
p = np.load(os.path.join(HERE, "results", "mmd_var_ratio_probe.npy"))
Gv, kv, rhov, deff, ratio = p.T
mask = rhov > 0
# restrict to large G where MC noise is smallest, vary rho within fixed (G,k)
for (g0,k0) in [(12.,10.),(40.,10.),(40.,5.)]:
    s = mask & (Gv==g0) & (kv==k0)
    r = rhov[s]; y = ratio[s]-1
    if len(r) >= 3 and np.all(y>0):
        q = np.polyfit(np.log(r), np.log(y), 1)[0]
        print(f"RBF G={g0:.0f} k={k0:.0f}: Var_ratio-1 ~ rho^{q:.3f} "
              f"(rho: {r.tolist()}, ratio: {ratio[s].round(3).tolist()})")
