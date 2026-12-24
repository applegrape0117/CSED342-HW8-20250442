"""Train, evaluate, compare and sample Problem 3 experiments on Linux or Windows."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from model_refined_config import GPTConfig, VARIANTS

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "refinement_results"
BASELINE_REPORTED = {
    "variant": "baseline",
    "validation_ppl": 8.193370960033855,
    "test_ppl": 8.053846004921429,
    "parameters": 4902400,
    "best_step": 5000,
    "source": "Baseline evaluation output supplied by the student",
}

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    temp.replace(path)

def command(file, *args, env=None, capture=False):
    cmd=[sys.executable,"-u",str(ROOT/file),*map(str,args)]
    print("+"," ".join(cmd),flush=True)
    return subprocess.run(cmd,cwd=ROOT,env=env,check=True,text=True,encoding="utf-8",
                          errors="replace",stdout=subprocess.PIPE if capture else None)

def run_dir(name):
    return ROOT/"runs"/f"refine_{name}"

def config_path(name):
    return ROOT/"configs"/"refinement"/f"{name}.json"

def completed(name):
    folder=run_dir(name)
    return all((folder/f).is_file() for f in ("best.pt","run_config.json","summary.json"))

def verify_run(name):
    folder=run_dir(name)
    cfg=GPTConfig(variant=name)
    actual=read(folder/"run_config.json")
    summary=read(folder/"summary.json")
    from dataclasses import asdict
    expected_train=read(config_path(name))["train"]
    if actual["module"]!="model_refined" or actual["model"]!=asdict(cfg) or actual["train"]!=expected_train:
        raise RuntimeError(f"{folder}: stored configuration differs from this experiment.")
    if (summary["steps"]!=expected_train["max_steps"] or summary["parameters"]!=cfg.expected_parameters()
        or not math.isfinite(summary["best_validation"]["perplexity"])):
        raise RuntimeError(f"{folder}: incomplete or inconsistent run.")
    return summary

def result(name, device, train_allowed):
    folder=run_dir(name)
    if not completed(name):
        if folder.exists() and any(folder.iterdir()):
            raise RuntimeError(f"{folder} is incomplete. Rename it before rerunning; nothing will be overwritten.")
        if not train_allowed:
            return None
        env=os.environ.copy()
        env["HW8_VARIANT"]=name
        command("train.py","--module","model_refined","--config",config_path(name),
                "--out",folder,"--device",device,env=env)
    summary=verify_run(name)
    if not (folder/"val_metrics.json").is_file():
        command("evaluate.py","--checkpoint",folder/"best.pt","--split","val","--device",device)
    metrics=read(folder/"val_metrics.json")
    if (metrics["split"]!="val" or metrics["parameters"]!=summary["parameters"]
        or metrics["checkpoint_step"]!=summary["best_step"]
        or not math.isclose(metrics["perplexity"], summary["best_validation"]["perplexity"],rel_tol=1e-4)):
        raise RuntimeError(f"{folder}: validation metrics do not match best checkpoint.")
    row={"variant":name,"validation_ppl":metrics["perplexity"],"test_ppl":None,
         "parameters":metrics["parameters"],"best_step":metrics["checkpoint_step"],
         "train_steps":summary["steps"],"wall_seconds":summary["wall_seconds"],
         "dataset_fingerprint":summary["dataset_fingerprint"],"source":str(folder.relative_to(ROOT))}
    write(RESULTS/f"{name}.json",row)
    return row

def baseline_result():
    folder=ROOT/"runs"/"baseline"
    row=dict(BASELINE_REPORTED)
    if all((folder/f).is_file() for f in ("val_metrics.json","test_metrics.json","summary.json")):
        val,test,summary=(read(folder/f) for f in ("val_metrics.json","test_metrics.json","summary.json"))
        if val["split"]!="val" or test["split"]!="test" or val["parameters"]!=4902400 or test["parameters"]!=4902400:
            raise RuntimeError("Local baseline metrics do not match baseline rules.")
        row.update(validation_ppl=val["perplexity"],test_ppl=test["perplexity"],
                   best_step=val["checkpoint_step"],source="runs/baseline",
                   dataset_fingerprint=summary["dataset_fingerprint"])
    return row

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--only",nargs="+",choices=VARIANTS,help="Train selected variants only; completed runs are kept.")
    p.add_argument("--collect-only",action="store_true",help="Do not train missing variants.")
    p.add_argument("--skip-check",action="store_true",help="Skip the CPU smoke checks (only after they have passed).")
    args=p.parse_args()
    if args.only and args.collect_only:
        p.error("--only and --collect-only cannot be used together")
    if not args.skip_check and not args.collect_only:
        command("check_refinements.py")
    selected=set(args.only or VARIANTS)
    rows=[baseline_result()]
    for name in VARIANTS:
        r=result(name,args.device,train_allowed=(name in selected and not args.collect_only))
        if r:
            rows.append(r)
    refined=rows[1:]
    fingerprints={r["dataset_fingerprint"] for r in rows if "dataset_fingerprint" in r}
    if len(fingerprints)>1:
        raise RuntimeError("Dataset fingerprints differ; do not compare.")
    winner=None
    if len(refined)==len(VARIANTS):
        # Select using validation only. No test result is read for the decision.
        winner=min(refined,key=lambda r:r["validation_ppl"])
        folder=run_dir(winner["variant"])
        command("evaluate.py","--checkpoint",folder/"best.pt","--split","test","--device",args.device)
        test=read(folder/"test_metrics.json")
        if test["checkpoint_step"]!=winner["best_step"] or test["parameters"]!=winner["parameters"]:
            raise RuntimeError("Test metric checkpoint mismatch.")
        winner["test_ppl"]=test["perplexity"]
        sample=command("sample.py","--checkpoint",folder/"best.pt","--prompt","Once upon a time",
                       "--device",args.device,capture=True)
        (RESULTS/"best_refined_sample.txt").write_text(sample.stdout,encoding="utf-8")
        write(RESULTS/f'{winner["variant"]}.json',winner)
    for r in rows:
        r["ppl_reduction_pct"]=100*(rows[0]["validation_ppl"]-r["validation_ppl"])/rows[0]["validation_ppl"]
    results={"all_variants_completed":len(refined)==len(VARIANTS),"rows":rows,
             "best_refined_by_validation":None if winner is None else winner["variant"],
             "best_overall_by_validation":None if winner is None else min(rows,key=lambda r:r["validation_ppl"])["variant"]}
    write(RESULTS/"comparison.json",results)
    fields=["variant","validation_ppl","test_ppl","parameters","best_step","ppl_reduction_pct","train_steps","wall_seconds","source"]
    with (RESULTS/"comparison.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)
    print("\nVariant         Val PPL    Test PPL    Parameters   Change %")
    for r in rows:
        test="-" if r["test_ppl"] is None else f'{r["test_ppl"]:.4f}'
        print(f'{r["variant"]:14} {r["validation_ppl"]:9.4f} {test:>11} {r["parameters"]:12,d} {r["ppl_reduction_pct"]:9.2f}')
    if winner:
        print("Best refinement (selected by validation):",winner["variant"])
        print("Best overall (selected by validation):",results["best_overall_by_validation"])
    else:
        print("Partial comparison: run the remaining experiments before final selection.")
    print("Results saved in:",RESULTS)

if __name__=="__main__":
    main()
