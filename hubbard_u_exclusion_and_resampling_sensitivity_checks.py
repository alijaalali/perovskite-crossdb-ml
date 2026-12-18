"""
Additional sensitivity and robustness checks for the Materials-Project-to-
Alexandria cross-database transfer study.

1. Chemical-subclass check for the small composition-novel Alexandria subset:
   element-composition comparison against the composition-overlapping subset,
   plus an independent evaluation of the composition-excluded model restricted
   to the novel subset alone.
2. Hubbard-+U-element-exclusion sensitivity: retrain and re-evaluate with every
   +U-applicable-element compound removed from both training and test data.
3. Sample-size-matched resampling: 20 independently resampled 1,348-compound
   training sets, to check whether transfer accuracy depends on the final
   model's larger training set.
4. Kolmogorov-Smirnov test and histogram overlap coefficient for the
   Materials-Project-versus-Alexandria Goldschmidt tolerance-factor
   distributions.
5. One-hot-encoded versus raw-numeric space-group feature comparison.
6. Training- and validation-set loss curves across boosting rounds, as an
   overfitting/underfitting diagnostic for the internal-validation model.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from pymatgen.core import Composition
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUTDIR = ROOT / "data"
RNG = 42
TARGETS = ["formation_energy_per_atom", "band_gap"]
HUBBARD_U_ELEMENTS = {"Co", "Cr", "Fe", "Mn", "Mo", "Ni", "V", "W"}
TRANSITION_METALS = set(
    "Sc Ti V Cr Mn Fe Co Ni Cu Zn Y Zr Nb Mo Tc Ru Rh Pd Ag Cd "
    "Hf Ta W Re Os Ir Pt Au Hg".split()
)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def reduced_formula(f):
    try:
        return Composition(f).reduced_formula
    except Exception:
        return None


mp = pd.read_parquet(DATA / "mp_perovskites.parquet")
alex = {f: pd.read_parquet(DATA / f"alexandria_{f}.parquet") for f in ["pbe", "pbesol", "scan"]}

mp["reduced_formula"] = mp["formula"].apply(reduced_formula)
for f in alex:
    alex[f]["reduced_formula"] = alex[f]["formula"].apply(reduced_formula)

mp["has_hubbard_u_element"] = mp.apply(
    lambda r: int(r["a_site"] in HUBBARD_U_ELEMENTS or r["b_site"] in HUBBARD_U_ELEMENTS), axis=1
)
for f in alex:
    alex[f]["has_hubbard_u_element"] = alex[f].apply(
        lambda r: int(r["a_site"] in HUBBARD_U_ELEMENTS or r["b_site"] in HUBBARD_U_ELEMENTS), axis=1
    )
mp["has_tm"] = mp.apply(
    lambda r: int(r["a_site"] in TRANSITION_METALS or r["b_site"] in TRANSITION_METALS), axis=1
)
for f in alex:
    alex[f]["has_tm"] = alex[f].apply(
        lambda r: int(r["a_site"] in TRANSITION_METALS or r["b_site"] in TRANSITION_METALS), axis=1
    )

mp_formulas = set(mp["reduced_formula"])

OUT = {}


def get_feature_cols(df, space_group_mode="raw"):
    magpie = [c for c in df.columns if c.startswith("MagpieData")]
    struct = ["tolerance_factor", "a", "b", "c", "alpha", "beta", "gamma", "volume", "nsites"]
    struct = [c for c in struct if c in df.columns]
    if space_group_mode == "raw":
        struct = ["space_group_number"] + struct
    return magpie + struct


def align(train_df, test_df, cols, train_oh=None, test_oh=None):
    Xtr = train_df[cols].to_numpy(dtype=float)
    Xte = test_df[cols].to_numpy(dtype=float)
    m = np.nanmean(Xtr, axis=0)
    Xtr = np.where(np.isnan(Xtr), m, Xtr)
    Xte = np.where(np.isnan(Xte), m, Xte)
    if train_oh is not None:
        Xtr = np.hstack([Xtr, train_oh])
        Xte = np.hstack([Xte, test_oh])
    return Xtr, Xte


def fit_xgb(Xtr, ytr, seed=42, eval_set=None):
    model = XGBRegressor(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.7, reg_lambda=1.0,
        n_jobs=8, random_state=seed,
        eval_metric="rmse" if eval_set is not None else None,
    )
    if eval_set is not None:
        model.fit(Xtr, ytr, eval_set=eval_set, verbose=False)
    else:
        model.fit(Xtr, ytr)
    return model


def metrics(y, p):
    return {"n": int(len(y)), "mae": float(mean_absolute_error(y, p)),
            "rmse": float(np.sqrt(mean_squared_error(y, p))), "r2": float(r2_score(y, p))}


cols_full = get_feature_cols(mp, "raw")

# ============================================================
# 1. novel-subset chemical-subclass check 
# ============================================================
log("=== 1. novel-composition chemical-subclass check ===")
itemA = {"chemistry_comparison": {}, "exclusion_model_on_novel_subset": {}}

for f in alex:
    adf = alex[f].dropna(subset=TARGETS).reset_index(drop=True)
    overlap_mask = adf["reduced_formula"].isin(mp_formulas)
    novel = adf.loc[~overlap_mask]
    overl = adf.loc[overlap_mask]
    itemA["chemistry_comparison"][f] = {
        "n_novel": int(len(novel)), "n_overlap": int(len(overl)),
        "frac_hubbard_u_element_novel": float(novel["has_hubbard_u_element"].mean()),
        "frac_hubbard_u_element_overlap": float(overl["has_hubbard_u_element"].mean()),
        "frac_tm_novel": float(novel["has_tm"].mean()),
        "frac_tm_overlap": float(overl["has_tm"].mean()),
        "tolfac_mean_novel": float(novel["tolerance_factor"].mean()),
        "tolfac_mean_overlap": float(overl["tolerance_factor"].mean()),
        "tolfac_std_novel": float(novel["tolerance_factor"].std()),
        "tolfac_std_overlap": float(overl["tolerance_factor"].std()),
    }
    log(f"  {f}: novel n={len(novel)}, +U-elem frac novel={novel['has_hubbard_u_element'].mean():.2f} "
        f"vs overlap={overl['has_hubbard_u_element'].mean():.2f}; TM frac novel={novel['has_tm'].mean():.2f} "
        f"vs overlap={overl['has_tm'].mean():.2f}")

# Refit the composition-excluded (1,059-compound) model, evaluate specifically
# on the n=11-31 novel subset of each functional (not the full unfiltered set).
alex_all_formulas = set()
for f in alex:
    alex_all_formulas |= set(alex[f]["reduced_formula"])
mp_excl = mp[~mp["reduced_formula"].isin(alex_all_formulas)].reset_index(drop=True)
log(f"  Composition-excluded training set: {len(mp_excl)} compounds (matches Section 4.3's 1,059).")

for target in TARGETS:
    itemA["exclusion_model_on_novel_subset"][target] = {}
    ytr = mp_excl[target].to_numpy(dtype=float)
    Xtr_full, _ = align(mp_excl, mp_excl, cols_full)
    model_excl = fit_xgb(Xtr_full, ytr, seed=42)
    for f in alex:
        adf = alex[f].dropna(subset=[target]).reset_index(drop=True)
        novel_mask = ~adf["reduced_formula"].isin(mp_formulas)
        novel = adf.loc[novel_mask]
        _, Xte = align(mp_excl, novel, cols_full)
        pred = model_excl.predict(Xte)
        yte = novel[target].to_numpy(dtype=float)
        itemA["exclusion_model_on_novel_subset"][target][f] = metrics(yte, pred)
        log(f"  exclusion-model-on-novel {target}/{f}: n={len(yte)} "
            f"R2={itemA['exclusion_model_on_novel_subset'][target][f]['r2']:.3f} "
            f"MAE={itemA['exclusion_model_on_novel_subset'][target][f]['mae']:.4f}")

OUT["itemA_novel_subset_chemical_subclass_check"] = itemA
json.dump(OUT, open(OUTDIR / "sensitivity_and_resampling_checks.json", "w"), indent=2, default=str)
log("Item A done.")

# ============================================================
# 2. +U-element-exclusion sensitivity 
# ============================================================
log("=== 2. +U-element exclusion sensitivity ===")
mp_noU = mp[mp["has_hubbard_u_element"] == 0].reset_index(drop=True)
log(f"  Excluding all +U-applicable-element compounds from training: "
    f"{len(mp_noU)} of {len(mp)} MP compounds remain.")

itemB = {"n_mp_excl_u": int(len(mp_noU)), "n_mp_total": int(len(mp)), "targets": {}}
for target in TARGETS:
    itemB["targets"][target] = {}
    ytr = mp_noU[target].to_numpy(dtype=float)
    Xtr, _ = align(mp_noU, mp_noU, cols_full)
    model = fit_xgb(Xtr, ytr, seed=42)
    for f in alex:
        adf = alex[f].dropna(subset=[target]).reset_index(drop=True)
        adf_noU = adf[adf["has_hubbard_u_element"] == 0].reset_index(drop=True)
        _, Xte = align(mp_noU, adf_noU, cols_full)
        pred = model.predict(Xte)
        yte = adf_noU[target].to_numpy(dtype=float)
        itemB["targets"][target][f] = metrics(yte, pred)
        log(f"  +U-excluded {target}/{f}: n_train={len(mp_noU)} n_test={len(yte)} "
            f"R2={itemB['targets'][target][f]['r2']:.3f} MAE={itemB['targets'][target][f]['mae']:.4f}")

OUT["itemB_hubbard_u_exclusion_sensitivity"] = itemB
json.dump(OUT, open(OUTDIR / "sensitivity_and_resampling_checks.json", "w"), indent=2, default=str)
log("Item B done.")

# ============================================================
# 3. sample-size-matched (n=1,348) transfer test 
# ============================================================
log("=== 3. sample-size-matched (n=1,348) transfer test ===")
N_SEEDS = 20
N_SUB = 1348
itemC = {"n_sub": N_SUB, "n_full": int(len(mp)), "n_seeds": N_SEEDS, "targets": {}}

rng_master = np.random.RandomState(RNG)
for target in TARGETS:
    itemC["targets"][target] = {f: [] for f in alex}
    for seed in range(N_SEEDS):
        sub_idx = rng_master.choice(len(mp), size=N_SUB, replace=False)
        mp_sub = mp.iloc[sub_idx].reset_index(drop=True)
        ytr = mp_sub[target].to_numpy(dtype=float)
        Xtr, _ = align(mp_sub, mp_sub, cols_full)
        model = fit_xgb(Xtr, ytr, seed=2000 + seed)
        for f in alex:
            adf = alex[f].dropna(subset=[target]).reset_index(drop=True)
            _, Xte = align(mp_sub, adf, cols_full)
            pred = model.predict(Xte)
            yte = adf[target].to_numpy(dtype=float)
            itemC["targets"][target][f].append(metrics(yte, pred))

itemC["summary"] = {t: {} for t in TARGETS}
for target in TARGETS:
    for f in alex:
        r2s = np.array([r["r2"] for r in itemC["targets"][target][f]])
        maes = np.array([r["mae"] for r in itemC["targets"][target][f]])
        itemC["summary"][target][f] = {
            "r2_mean": float(r2s.mean()), "r2_std": float(r2s.std()),
            "mae_mean": float(maes.mean()), "mae_std": float(maes.std()),
        }
        log(f"  n=1348 {target}/{f}: R2={r2s.mean():.3f}+-{r2s.std():.3f} "
            f"MAE={maes.mean():.4f}+-{maes.std():.4f}")

OUT["itemC_sample_size_matched_transfer"] = itemC
json.dump(OUT, open(OUTDIR / "sensitivity_and_resampling_checks.json", "w"), indent=2, default=str)
log("Item C done.")

# ============================================================
# 4. KS test / overlap coefficient, tolerance factor 
# ============================================================
log("=== 4. KS test / overlap coefficient, tolerance factor ===")
itemD = {}
mp_tol = mp["tolerance_factor"].dropna().to_numpy()
bins = np.linspace(min(mp_tol.min(), *[alex[f]["tolerance_factor"].min() for f in alex]) - 0.01,
                    max(mp_tol.max(), *[alex[f]["tolerance_factor"].max() for f in alex]) + 0.01, 60)

for f in alex:
    a_tol = alex[f]["tolerance_factor"].dropna().to_numpy()
    ks_stat, ks_p = stats.ks_2samp(mp_tol, a_tol)
    h_mp, _ = np.histogram(mp_tol, bins=bins, density=True)
    h_a, _ = np.histogram(a_tol, bins=bins, density=True)
    bin_width = bins[1] - bins[0]
    overlap_coef = float(np.sum(np.minimum(h_mp, h_a)) * bin_width)
    itemD[f] = {"ks_stat": float(ks_stat), "ks_p": float(ks_p), "overlap_coefficient": overlap_coef,
                "n_mp": int(len(mp_tol)), "n_alex": int(len(a_tol))}
    log(f"  {f}: KS D={ks_stat:.3f} p={ks_p:.2e} overlap_coef={overlap_coef:.3f}")

OUT["itemD_tolerance_factor_ks_overlap"] = itemD
json.dump(OUT, open(OUTDIR / "sensitivity_and_resampling_checks.json", "w"), indent=2, default=str)
log("Item D done.")

# ============================================================
# 5. space group as one-hot categorical vs raw integer 
# ============================================================
log("=== 5. space group categorical encoding ===")
sg_values = sorted(mp["space_group_number"].unique())
sg_index = {v: i for i, v in enumerate(sg_values)}


def onehot_sg(df):
    oh = np.zeros((len(df), len(sg_values)), dtype=float)
    for i, v in enumerate(df["space_group_number"].to_numpy()):
        oh[i, sg_index.get(v, 0)] = 1.0
    return oh


cols_noSG = get_feature_cols(mp, "onehot")
itemE = {"n_space_groups": len(sg_values), "targets": {}}

for target in TARGETS:
    itemE["targets"][target] = {"internal_80_20": {}, "transfer": {}}
    rng = np.random.RandomState(RNG)
    idx = rng.permutation(len(mp))
    n_test = int(0.2 * len(mp))
    test_idx, train_idx = idx[:n_test], idx[n_test:]
    mp_train, mp_test = mp.iloc[train_idx].reset_index(drop=True), mp.iloc[test_idx].reset_index(drop=True)

    Xtr_num, Xte_num = align(mp_train, mp_test, cols_noSG)
    Xtr_oh, Xte_oh = onehot_sg(mp_train), onehot_sg(mp_test)
    Xtr = np.hstack([Xtr_num, Xtr_oh])
    Xte = np.hstack([Xte_num, Xte_oh])
    ytr = mp_train[target].to_numpy(dtype=float)
    yte = mp_test[target].to_numpy(dtype=float)
    model_int = fit_xgb(Xtr, ytr, seed=42)
    pred = model_int.predict(Xte)
    itemE["targets"][target]["internal_80_20"] = metrics(yte, pred)

    Xtr_full_num, _ = align(mp, mp, cols_noSG)
    Xtr_full_oh = onehot_sg(mp)
    Xtr_full = np.hstack([Xtr_full_num, Xtr_full_oh])
    ytr_full = mp[target].to_numpy(dtype=float)
    model_full = fit_xgb(Xtr_full, ytr_full, seed=42)
    for f in alex:
        adf = alex[f].dropna(subset=[target]).reset_index(drop=True)
        _, Xte_num_a = align(mp, adf, cols_noSG)
        Xte_a = np.hstack([Xte_num_a, onehot_sg(adf)])
        pred_a = model_full.predict(Xte_a)
        yte_a = adf[target].to_numpy(dtype=float)
        itemE["targets"][target]["transfer"][f] = metrics(yte_a, pred_a)
        log(f"  onehot-SG {target}/{f} transfer: R2={itemE['targets'][target]['transfer'][f]['r2']:.3f} "
            f"MAE={itemE['targets'][target]['transfer'][f]['mae']:.4f}")
    log(f"  onehot-SG {target} internal: R2={itemE['targets'][target]['internal_80_20']['r2']:.3f}")

OUT["itemE_space_group_onehot_vs_raw"] = itemE
json.dump(OUT, open(OUTDIR / "sensitivity_and_resampling_checks.json", "w"), indent=2, default=str)
log("Item E done.")

# ============================================================
# 6. train/validation loss curves 
# ============================================================
log("=== 6. train/validation loss curves ===")
itemF = {"targets": {}}
loss_curves = {}
for target in TARGETS:
    rng = np.random.RandomState(RNG)
    idx = rng.permutation(len(mp))
    n_test = int(0.2 * len(mp))
    test_idx, train_idx = idx[:n_test], idx[n_test:]
    mp_train, mp_test = mp.iloc[train_idx].reset_index(drop=True), mp.iloc[test_idx].reset_index(drop=True)
    Xtr, Xte = align(mp_train, mp_test, cols_full)
    ytr, yte = mp_train[target].to_numpy(dtype=float), mp_test[target].to_numpy(dtype=float)
    model = fit_xgb(Xtr, ytr, seed=42, eval_set=[(Xtr, ytr), (Xte, yte)])
    res = model.evals_result()
    train_curve = res["validation_0"]["rmse"]
    val_curve = res["validation_1"]["rmse"]
    loss_curves[target] = {"train_rmse": train_curve, "val_rmse": val_curve}
    itemF["targets"][target] = {
        "final_train_rmse": float(train_curve[-1]), "final_val_rmse": float(val_curve[-1]),
        "min_val_rmse": float(min(val_curve)), "min_val_round": int(np.argmin(val_curve)),
        "n_rounds": len(train_curve),
    }
    log(f"  {target}: final train RMSE={train_curve[-1]:.4f}, final val RMSE={val_curve[-1]:.4f}, "
        f"min val RMSE={min(val_curve):.4f} at round {np.argmin(val_curve)}/{len(train_curve)}")

json.dump(loss_curves, open(OUTDIR / "training_validation_loss_curves.json", "w"))
OUT["itemF_loss_curves_summary"] = itemF
json.dump(OUT, open(OUTDIR / "sensitivity_and_resampling_checks.json", "w"), indent=2, default=str)
log("Item F done. ALL ITEMS COMPLETE.")
