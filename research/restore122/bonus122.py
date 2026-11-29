#!/usr/bin/env python3
"""R122 declared equal-mark/diffuse-prior categorical control, not native engine data."""
from pathlib import Path
import hashlib
import json
import math
import platform
import sys
import time
import traceback
import numpy as np

STAGE = Path(__file__).resolve().parent
REG = STAGE / "REGISTRATION.json"
PINNED_REG_SHA = "24bb5367646fb31b7e2b469a02cd98cacaedd084ac6a8d25b95f0d3071bc1cfd"
SEED = 12270
REPS = 1024
C_BONUS = 1.4
Q_MARK = 1.0
TOL = 1e-10

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def waves(budget):
    t = 0
    while t < budget:
        width = 1 if t < 2 else (2 if t == 2 else 4)
        width = min(width, budget - t)
        yield t, width
        t += width

def birth_probability(n, k, reward_ratio):
    return (n - k) / (n - k + reward_ratio * k)

def stats(x):
    x = np.asarray(x, dtype=np.float64)
    return {"mean": float(np.mean(x)),
            "se": float(np.std(x, ddof=1) / math.sqrt(len(x))),
            "min": int(np.min(x)), "max": int(np.max(x))}

def factorization_check(weights, seen):
    total = weights.sum()
    probability = weights / total
    new_weight = weights[~seen].sum()
    old_weight = weights[seen].sum()
    reconstructed = np.zeros_like(weights)
    if new_weight > 0:
        reconstructed[~seen] = (new_weight / total) * weights[~seen] / new_weight
    if old_weight > 0:
        reconstructed[seen] = (old_weight / total) * weights[seen] / old_weight
    wlong = weights.astype(np.longdouble)
    pref = np.asarray(wlong / wlong.sum(), dtype=np.float64)
    return float(np.max(np.abs(probability-reconstructed))), float(np.max(np.abs(probability-pref)))

def run_lane(n, alpha, prior_name, seed_sequence):
    started = time.perf_counter()
    beta = alpha * math.log(n)
    if prior_name == "uniform":
        prior = np.full(n, 1.0/n)
    elif prior_name == "cosine":
        prior = (1.0 + 0.5 * np.cos(2*np.pi*np.arange(n)/n)) / n
        prior = prior / prior.sum()
    else:
        raise ValueError(prior_name)
    assert np.all(prior > 0) and abs(prior.sum()-1) <= TOL
    prior_bound = float(n * prior.max())
    delta = beta * C_BONUS * prior_bound * math.sqrt(n) / n
    ratio = math.exp(beta * Q_MARK)
    ratio_lower = ratio * math.exp(delta)
    ratio_upper = ratio * math.exp(-delta)
    assert ratio_upper >= 1
    rng = np.random.default_rng(seed_sequence)
    counts = np.zeros((REPS,n), dtype=np.int32)
    k_actual = np.zeros(REPS, dtype=np.int32)
    k_lower = np.zeros(REPS, dtype=np.int32)
    k_upper = np.zeros(REPS, dtype=np.int32)
    rows = np.arange(REPS)
    draw_checks = 0
    norm_error = 0.0
    factor_error = 0.0
    longdouble_error = 0.0
    new_mass_error = 0.0
    min_lower_slack = n
    min_upper_slack = n
    max_category = 0
    factor_cases = 0
    sample_records = []
    for t,width in waves(n):
        # Freeze values/count bonus through the entire quiescent wave.
        seen = counts > 0
        q = Q_MARK * seen
        bonus = C_BONUS * math.sqrt(t) * prior[None,:] / (1.0 + counts)
        logits = beta * (q + bonus)
        logits -= logits.max(axis=1,keepdims=True)
        weights = np.exp(logits)
        total = weights.sum(axis=1)
        norm_error = max(norm_error, float(np.max(np.abs((weights/total[:,None]).sum(axis=1)-1))))
        choices = np.empty((width,REPS),dtype=np.int32)
        for j in range(width):
            unseen_weight = np.sum(np.where(~seen,weights,0.0),axis=1)
            seen_weight = np.sum(np.where(seen,weights,0.0),axis=1)
            new_mass_error = max(new_mass_error,float(np.max(np.abs((unseen_weight+seen_weight)/total-1))))
            p_new = unseen_weight / total
            assert np.all(p_new >= -TOL) and np.all(p_new <= 1+TOL)
            # Two uniforms give exactly the same categorical probabilities.
            u = rng.random(REPS)
            v = rng.random(REPS)
            novel = u < p_new
            mask = np.where(novel[:,None],~seen,seen)
            conditional = np.where(mask,weights,0.0)
            cdf = np.cumsum(conditional,axis=1)
            group_total = cdf[:,-1]
            assert np.all(group_total > 0)
            targets = v * group_total
            # Right-sided inversion skips zero-probability prefixes even at v=0.
            selected = np.sum(cdf <= targets[:,None],axis=1)
            assert np.all((selected >= 0) & (selected < n))
            assert np.array_equal(~seen[rows,selected],novel)
            assert np.all(weights[rows,selected] > 0)
            if t in (0,1,2,4,16,n-4) and j == 0:
                for rep in range(4):
                    ferr,lerr = factorization_check(weights[rep],seen[rep])
                    factor_error = max(factor_error,ferr)
                    longdouble_error = max(longdouble_error,lerr)
                    factor_cases += 1
                sample_records.append({"clock":t,"first_path_k":int(k_actual[0]),
                                      "first_path_new_probability":float(p_new[0]),
                                      "first_path_chosen_category":int(selected[0])})
            # Shared discovery uniform constructs the registered comparison coupling.
            p_lower = birth_probability(n,k_lower,ratio_lower)
            p_upper = birth_probability(n,k_upper,ratio_upper)
            k_lower += (u < p_lower)
            k_upper += (u < p_upper)
            k_actual += novel
            seen[rows,selected] = True
            choices[j] = selected
            assert np.all(k_lower <= k_actual), ("lower coupling violation",n,alpha,prior_name,t,j)
            assert np.all(k_actual <= k_upper+3), ("upper coupling violation",n,alpha,prior_name,t,j)
            min_lower_slack = min(min_lower_slack,int(np.min(k_actual-k_lower)))
            min_upper_slack = min(min_upper_slack,int(np.min(k_upper+3-k_actual)))
            draw_checks += REPS
            max_category = max(max_category,int(selected.max()))
        # Complete all marks at the end of the wave; repeated categories accumulate.
        for selected in choices:
            np.add.at(counts,(rows,selected),1)
        assert np.all(counts.sum(axis=1) == t+width)
        assert np.array_equal((counts > 0).sum(axis=1),k_actual)
    assert draw_checks == REPS*n
    assert norm_error <= TOL and factor_error <= TOL and longdouble_error <= TOL and new_mass_error <= TOL
    assert np.all(counts.sum(axis=1) == n)
    p_one = float(np.mean(k_actual == 1))
    one_se = math.sqrt(p_one*(1-p_one)/REPS)
    result = {"n":n,"alpha":alpha,"beta":beta,"q":Q_MARK,"c":C_BONUS,
              "prior":prior_name,"C":prior_bound,"delta":delta,"budget":n,
              "wave_schedule":"1,1,2,4,...; shortened only if budget remainder",
              "seed_entropy":seed_sequence.entropy,"seed_spawn_key":list(seed_sequence.spawn_key),
              "paths":REPS,"draws":draw_checks,
              "actual_K":stats(k_actual),"lower_K":stats(k_lower),"upper_K":stats(k_upper),
              "P_K1":p_one,"P_K1_se":one_se,
              "coupling_violations":0,"min_lower_slack":min_lower_slack,
              "min_upper_plus3_slack":min_upper_slack,
              "max_probability_normalization_error":norm_error,
              "max_group_partition_error":new_mass_error,
              "factorization_cases":factor_cases,
              "max_factorization_error":factor_error,
              "max_longdouble_probability_error":longdouble_error,
              "max_selected_category":max_category,
              "samples":sample_records,"runtime_seconds":time.perf_counter()-started}
    return result,k_actual,k_lower,k_upper

def main():
    started = time.perf_counter()
    input_before = {"REGISTRATION.json":sha(REG),"bonus122.py":sha(__file__),
                    "THEORY_REGISTERED122.md":sha(STAGE/"THEORY_REGISTERED122.md")}
    assert input_before["REGISTRATION.json"] == PINNED_REG_SHA
    registration = json.loads(REG.read_text())
    assert registration["seeds"]["bonus"] == SEED
    assert registration["expected"]["bonus_paths"] == 8192
    assert registration["contract_sha"] == input_before["THEORY_REGISTERED122.md"]
    configs = [(n,a,p) for n in (128,512) for a in (1,2) for p in ("uniform","cosine")]
    seeds = np.random.SeedSequence(SEED).spawn(len(configs))
    results=[];actual=[];lower=[];upper=[]
    for config,seed in zip(configs,seeds):
        result,ka,kl,ku = run_lane(*config,seed)
        results.append(result);actual.append(ka);lower.append(kl);upper.append(ku)
        print(json.dumps({"lane":config,"delta":result["delta"],"actual_K":result["actual_K"],
                          "lower_K":result["lower_K"],"upper_K":result["upper_K"],
                          "P_K1":result["P_K1"],"seconds":result["runtime_seconds"]}),flush=True)
    assert sum(x["paths"] for x in results)==8192
    assert sum(x["draws"] for x in results)==2621440
    artifact = STAGE/"BONUS_PATHS122.npz"
    np.savez_compressed(artifact,actual_K=np.stack(actual),lower_K=np.stack(lower),
                        upper_K=np.stack(upper),n=np.array([x[0] for x in configs]),
                        alpha=np.array([x[1] for x in configs]),
                        prior=np.array([x[2] for x in configs]))
    # Verify serialization of the reusable path results.
    with np.load(artifact,allow_pickle=False) as data:
        assert np.array_equal(data["actual_K"],np.stack(actual))
        assert np.array_equal(data["lower_K"],np.stack(lower))
        assert np.array_equal(data["upper_K"],np.stack(upper))
    input_after = {name:sha(STAGE/name) for name in input_before}
    assert input_before == input_after
    report = {"status":"COMPLETED_VERIFIED_SCOPED_CONTROL","exit_code":0,
              "assertion_tested":"8192 declared equal-mark diffuse-prior categorical paths; each of 2621440 draws obeys coupled lower_K <= actual_K <= upper_K+3; probability factorization, normalization, fixed-total counts and artifact roundtrip checked.",
              "scope":"Software control with deterministic q=1; not native engine data or full-path total-variation result.",
              "counts":{"lanes":8,"paths":8192,"draws":2621440,
                        "factorization_cases":sum(x["factorization_cases"] for x in results)},
              "seed":SEED,"generator":"numpy Generator PCG64, 8 SeedSequence children",
              "command":"python3 -u bonus122.py",
              "input_hashes_before":input_before,"input_hashes_after":input_after,
              "versions":{"python":sys.version,"numpy":np.__version__,"platform":platform.platform()},
              "artifact":{"path":str(artifact),"sha256":sha(artifact),"bytes":artifact.stat().st_size},
              "runtime_seconds":time.perf_counter()-started,"lanes":results,
              "max_normalization_error":max(x["max_probability_normalization_error"] for x in results),
              "max_factorization_error":max(x["max_factorization_error"] for x in results),
              "max_longdouble_error":max(x["max_longdouble_probability_error"] for x in results),
              "coupling_violations":0,
              "skill_context_used":"physmath-research-loop 1.3.0 CODING_LOOP C5-C8 and POLICY_INTEGRATION; parent theory registration"}
    (STAGE/"BONUS122.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({"status":report["status"],"counts":report["counts"],
                      "runtime_seconds":report["runtime_seconds"],
                      "output_sha256":sha(STAGE/"BONUS122.json")}),flush=True)

if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        (STAGE/"BONUS122.json").write_text(json.dumps({"status":"FAILED","error":repr(exc),
                                                    "traceback":traceback.format_exc()},indent=2)+"\n")
        raise
