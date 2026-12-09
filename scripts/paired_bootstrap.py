import os, sys
sd = int(sys.argv[1]); sys.argv = ['exp3.py', 'none']
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'run_revision.py')).read())
P = {}
P["ERM (LightGBM)"] = np.load(f"{CACHE}/erm_{sd}_{int(s_TR.sum())}.npy")
P["Elkan–Noto"], _ = elkan_noto(sd, s_TR)
for nm, k in (("uPU (MLP)", "upu2"), ("nnPU (MLP)", "nnpu2"), ("SAR-EM", "saram"), ("LUPI distillation (raw labels)", "distill"), ("CLiP-PU", "clip")):
    P[nm] = np.load(f"{CACHE}/{k}_{sd}.npy")
pt = {k: v[nV:] for k, v in P.items()}; th = {k: thresholds(v, s_VA) for k, v in P.items()}
b = boot_compare(s_TE, pt, w_TE, sex_TE, th, "CLiP-PU", TE_groups, n=NB, seed=sd, keys=("AUC", "AUC_Girl", "TPRgap_SEX", "TPR_Girl", "FPR"))
b["seed"] = sd; b.to_csv(f"{OUT3}/R1_boot_seed{sd}.csv", index=False); print("done", sd)
