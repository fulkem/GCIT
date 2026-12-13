#!/usr/bin/env python3
"""GCIT final release gate v2: read-only validation of completed experiment.
Writes a new QC report and inventory; does not modify any experimental output.
"""
import argparse
import hashlib
import itertools
import json
import os
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd

TARGETS = ("HCT116", "LS174T", "SW480")
HORIZONS = (24, 48, 72)
QS = (.10, .20, .25, .30, .50)
LAYERS = ("STRING", "HIPPIE", "BioGRID", "OmniPath", "IntAct")
RULES = ("fixed_threshold", "source_prevalence_topk")
MODES = ("piecewise", "source_trajectory")
VARIANTS = ("real", "rewired", "nograph")
METHODS = list(itertools.product(MODES, VARIANTS)) + [
    ("persistence_12h", "reference"), ("source_mean_future_abs", "reference")
]

def validate_topology(directory):
    protocol = json.loads((directory / "protocol.json").read_text())
    df = pd.read_csv(directory / "topological_excess.tsv", sep="\t")
    if protocol.get("rows") != 3600 or len(df) != 3600:
        raise ValueError("Expected 3600 rows in both protocol and table")
    if "uniform stub-pairing multigraph" not in protocol.get("null", ""):
        raise ValueError("Unexpected configuration-model protocol")
    keys = ["target", "horizon", "q", "activity_rule", "method", "variant", "layer"]
    expected = {(t,h,q,r,method,v,l)
                for t,h,q,r,(method,v),l in itertools.product(
                    TARGETS,HORIZONS,QS,RULES,METHODS,LAYERS)}
    actual = set(df[keys].itertuples(index=False, name=None))
    if actual != expected or df.duplicated(keys).any():
        raise ValueError(f"Grid mismatch: {len(expected-actual)} missing, "
                         f"{len(actual-expected)} unexpected; check duplicates")
    integer_cols = ["n_edges","common_active_nodes","false_negative_nodes",
        "false_positive_nodes","common_degree","false_negative_degree",
        "false_positive_degree","missed_edges","spurious_edges","observed_edge_error",
        "source_only_k"]
    numeric_cols = integer_cols + ["threshold","expected_missed_cm","expected_spurious_cm",
        "expected_edge_error_cm","observed_error_fraction","expected_error_fraction_cm","xi_cm"]
    vals = df[numeric_cols].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(vals.to_numpy()).all():
        raise ValueError("Nonfinite diagnostic values")
    for col in integer_cols:
        x = vals[col].to_numpy()
        if np.any(x < 0) or np.any(x != np.floor(x)):
            raise ValueError(f"Invalid nonnegative integer count: {col}")
    m,c,n,p = (vals[x].to_numpy(float) for x in
               ["n_edges","common_degree","false_negative_degree","false_positive_degree"])
    missed,spurious,L = (vals[x].to_numpy(float) for x in
                        ["missed_edges","spurious_edges","observed_edge_error"])
    if np.any(m <= 0) or np.any(c+n+p > 2*m) or np.any(L > m):
        raise ValueError("Invalid edge totals or degree volumes")
    if np.any(L != missed+spurious) or np.any(L > n+p):
        raise ValueError("Edge error identity or degree bound failed")
    em = (c*n+n*(n-1)/2)/(2*m-1)
    es = (c*p+p*(p-1)/2)/(2*m-1)
    calculated = {"expected_missed_cm":em,"expected_spurious_cm":es,
                  "expected_edge_error_cm":em+es,
                  "observed_error_fraction":L/m,
                  "expected_error_fraction_cm":(em+es)/m,
                  "xi_cm":(L-em-es)/m}
    for col,x in calculated.items():
        if not np.allclose(vals[col].to_numpy(), x, rtol=1e-10, atol=1e-12):
            raise ValueError(f"Recomputed formula disagrees with {col}")
    return "3600 unique factorial rows; finite values, error identity, degree bound, CM formulas and Xi normalization verified"

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, default=os.environ.get("PROJECT"))
    a = p.parse_args()
    if a.project is None:
        p.error("--project required if PROJECT is unset")
    project = Path(a.project).resolve()
    root = project/"results/fresh_loco_staged"
    evaluation = project/"results/fresh_evaluation_v2"
    topology = project/"results/topological_excess_v1"
    out = project/"results/final_release_qc"
    out.mkdir(parents=True, exist_ok=True)
    checks = []
    def check(name, ok, detail=""):
        checks.append(dict(check=name,passed=bool(ok),detail=str(detail)))
        print("PASS" if ok else "FAIL",name,detail,flush=True)
    def attempt(name, fn):
        try:
            check(name, True, fn())
        except Exception as exc:
            check(name, False, f"{type(exc).__name__}: {exc}")
    def table(path, rows):
        d = pd.read_csv(path,sep="\t")
        if len(d)!=rows:
            raise ValueError(f"{len(d)}/{rows} rows")
        return f"{len(d)}/{rows} rows"
    def marker(path, token):
        if not path.is_file() or token not in path.read_text(errors="replace"):
            raise ValueError(f"Marker {token} missing from {path}")
        return str(path)
    def tasks_check():
        t = pd.read_csv(root/"tasks.tsv",sep="\t")
        if len(t)!=216 or not t["out"].is_unique:
            raise ValueError("Invalid task count or duplicate outputs")
        completed = t["out"].map(lambda x:(Path(x)/"COMPLETE.json").is_file())
        if not completed.all():
            raise ValueError(f"{completed.sum()}/216 stamps")
        return "216 unique outputs; 216/216 completion stamps"
    def frozen_plan():
        proc = subprocess.run(["sha256sum","-c","PLAN.sha256"],cwd=root,
                              capture_output=True,text=True,check=True)
        return proc.stdout.strip()
    attempt("Frozen plan hashes", frozen_plan)
    attempt("Model completion",tasks_check)
    check("Preflight marker",(root/"PREFLIGHT_PASS").is_file())
    log = project/"logs/evaluation_2211906.log"
    for token in ("EXTRA_AUDIT_PASS","EVALUATION_PASS"):
        attempt(token,lambda token=token:marker(log,token))
    for mode in MODES:
        for filename,n in [("learnability_90.tsv",90),("added_value_90.tsv",90),("topology.tsv",270)]:
            path=evaluation/"temporal"/mode/filename
            attempt(str(path.relative_to(project)),lambda path=path,n=n:table(path,n))
    for rel,n in [("methods/matched_method_comparison.tsv",270),
                  ("endpoint/endpoint_metrics.tsv",27),("endpoint/endpoint_edges.tsv",135)]:
        attempt(rel,lambda rel=rel,n=n:table(evaluation/rel,n))
    attempt("Topological-excess artifact validation",lambda:validate_topology(topology))
    topo_log=project/"logs/topological_excess.log"
    log_marker=topo_log.is_file() and "TOPOLOGICAL_EXCESS_PASS" in topo_log.read_text(errors="replace")
    if not log_marker:
        print("WARNING: original topology log marker missing; do not fabricate it. "
              "Artifact checks replace the log-only gate.",flush=True)
    inventory=[]
    def inventory_check():
        for directory in (evaluation,topology):
            if not directory.is_dir(): raise FileNotFoundError(directory)
            for path in sorted(directory.rglob("*")):
                if not path.is_file(): continue
                with path.open("rb") as f:
                    digest=hashlib.file_digest(f,"sha256").hexdigest()
                inventory.append(dict(file=str(path.relative_to(project)),bytes=path.stat().st_size,sha256=digest))
        pd.DataFrame(inventory).to_csv(out/"evaluation_file_manifest_v2.tsv",sep="\t",index=False)
        return f"{len(inventory)} files"
    attempt("Evaluation SHA-256 inventory",inventory_check)
    passed=all(x["passed"] for x in checks)
    report=dict(passed=passed,checks=checks,inventoried_files=len(inventory),
                original_topology_log_marker_found=log_marker,
                scope="Artifact validation, not a fresh audit of underlying graphs/predictions or independent rerun of statistical tests.")
    (out/"final_gate_v2.json").write_text(json.dumps(report,indent=2)+"\n")
    print("FINAL_GATE_V2_PASS" if passed else "FINAL_GATE_V2_FAIL",flush=True)
    return 0 if passed else 1

if __name__=="__main__":
    raise SystemExit(main())
