"""Read-only final audit against preserved experimental artifacts, no inference."""
import ast
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys

from run_common_benchmark import verify_freeze, sha, event_summary, check_ref
from calibrate_baselines import EXTERNAL, verify_external
from analyze_errors import inspect_inputs, analyze
from shot_detection.evaluation.event_metrics import HARD, GRADUAL, counts, typed_counts

ROOT=Path.cwd().resolve()
HEAD="fac9ad3702551a811614c772eed1f09d6a5fada6"
OUT=Path("logs/evaluation/final_validation_v1/audit")
DATA=Path.home()/"datasets/clipshots"
P12=Path("docs/evidence/phase12")
CAP=Path("logs/evaluation/full_24h_v1_validation")
RUN=Path("logs/training/full_24h_v1")
E16=Path("docs/evidence/phase16")
E15=Path("docs/evidence/phase15")
FROZEN="configs/evaluation/common_benchmark_v1.json"
SOURCES={
    FROZEN:"941aa442bd6d19cfecea341f768890b243f34c27c663e195fb16a77876617299",
    "docs/evidence/phase14/official_test/summary.json":"58a9ddf60190c196cbd8c1c09ca1c64632d8896cde2a6bdef90fe3aaaf85afad",
    str(E15/"summary.json"):"353990b656b2c20d0bd38807da5b7559ccfaabe7f328e4477d80dc94488a778d",
    str(E16/"summary.json"):"687d70cdbf25ab4bf966b092e042a4f8a89210eabf83f9d3c964175fdda23ee5",
    str(RUN/"epoch_0008.pt"):"7a249cf2980f33fe6a71a1726b146b9cf3d6f1575633eca2b48724a6b2d7ce4e",
    "scripts/evaluation/run_common_benchmark.py":"a18c615e5ef8444815311ac8f28f4b16061d03d0ead928d84f30134ea688b457",
    "configs/dataset/clipshots_pipeline_v1.json":"9c9f41f4b7c5e1ad8806d644a72270bf94c11e92a5dae3a5688a2ae1cbf66f92",
}
METHODS=("B01","B02","M01")
NEW_FILES=("scripts/evaluation/validate_final_reproducibility.py","scripts/inference/demo_lightweight_sbd.py",
           "slurm/evaluation/final_validation_cpu.sbatch","slurm/evaluation/final_validation_gpu.sbatch")

def require(ok,msg):
    if not ok: raise RuntimeError(msg)

def git(*args):
    return subprocess.check_output(["git",*args],universal_newlines=True).strip()

def load(p):
    return json.loads(Path(p).read_text())

def rows(p):
    with Path(p).open() as f:
        for line in f:
            if line.strip(): yield json.loads(line)

def verify(p,h,results):
    require(sha(p)==h,"Checksum mismatch: "+str(p))
    results[str(p)]=h

def write(p,obj):
    with Path(p).open("x") as f: json.dump(obj,f,sort_keys=True,indent=2,allow_nan=False);f.write("\n")

def repo_audit():
    require(Path(git("rev-parse","--show-toplevel")).resolve()==ROOT,"Wrong directory")
    # Also executable after Phase 17 closure, provided all original tracked files remain unchanged.
    head=git("rev-parse","HEAD")
    subprocess.run(["git","merge-base","--is-ancestor",HEAD,head],check=True)
    require(not git("status","--porcelain","--untracked-files=no"),"Tracked modifications present")
    require(set(git("ls-files","--others","--exclude-standard").splitlines())<=set(NEW_FILES),
            "Unexpected untracked files")
    old=Path.home()/"projects/shot-boundary-detection"
    require(git("-C",str(old),"rev-parse","HEAD")=="94c8715ce34d022482e9e1f4ffc0dbf2e96dda90"
            and not git("-C",str(old),"status","--porcelain"),"Previous project changed")
    files=git("ls-tree","-r","--name-only",HEAD).splitlines()
    inventory={}
    for rel in files:
        p=Path(rel)
        require(p.is_file() and not p.is_symlink() and ROOT in p.resolve().parents,"Unsafe file "+rel)
        blob=subprocess.check_output(["git","show",HEAD+":"+rel])
        h=hashlib.sha256(blob).hexdigest()
        # README/status/roadmap/decisions can evolve following Phase 17; source remains frozen.
        if head==HEAD or rel not in ("README.md","docs/STATUS.md","docs/ROADMAP.md","docs/DECISIONS.md"):
            require(sha(p)==h,"Tracked baseline bytes changed: "+rel)
        require(not rel.startswith(("logs/","datasets/")) or p.name==".gitkeep",
                "Unexpected data/log payload in Git: "+rel)
        require(p.suffix not in (".pt",".pth",".mp4",".npz",".zip"),"Unexpected bulk payload in Git")
        inventory[rel]={"sha256_at_phase16":h,"bytes":len(blob)}
    paths=set(git("ls-files").splitlines())|set(NEW_FILES)
    py=0;sh=0
    for p in sorted(paths):
        path=Path(p)
        if path.suffix==".py":
            ast.parse(path.read_bytes(),filename=p);py+=1
        elif path.suffix in (".sh",".sbatch"):
            subprocess.run(["bash","-n",p],check=True);sh+=1
        elif path.suffix==".json":
            load(path)
    print("PASS: original Git snapshot, Python syntax, shell syntax and JSON",flush=True)
    return {"phase16_checkpoint":HEAD,"audit_head":head,"tracked_file_count":len(inventory),
            "tracked_snapshot_bytes":sum(x["bytes"] for x in inventory.values()),
            "python_files_parsed":py,"shell_files_parsed":sh,"tracked_inventory":inventory}

def dataset_audit(cfg,meta,checked):
    pipe=load("configs/dataset/clipshots_pipeline_v1.json")
    for p,h in pipe["component_configuration_sha256"].items(): verify(p,h,checked)
    for group in ("source_sha256","validation_evidence_sha256"):
        for p,h in pipe[group].items(): verify(DATA/p,h,checked)
    for p,h in meta["training_signature"]["dataset_artifacts"].items(): verify(DATA/p,h,checked)
    verify(DATA/"annotations/test.json","8fc882eef50ef769ce210ae7e2d0de51fc1a9b6348ec487df5b573815c5dee76",checked)
    canonical=list(rows(DATA/"manifests/dataset_manifest.jsonl"))
    split=list(rows(DATA/"manifests/development_split_v1.jsonl"))
    canonical_ids = {(r["split"], r["filename"]) for r in canonical}
    split_ids = {(r["source_split"], r["filename"]) for r in split}
    require(len(canonical)==len(split)==len(canonical_ids)==len(split_ids)==5917
            and canonical_ids==split_ids,"Manifest identity mismatch")
    roles=Counter(r["role"] for r in split)
    expected={"training":3273,"validation":364,"supplemental":1752,"test":500,
              "excluded_conflict":16,"excluded_redundant":11,"excluded_unavailable":1}
    require(dict(roles)==expected,"Split role counts mismatch")
    active=[r for r in split if r["role"] in ("training","validation","supplemental","test")]
    require(len(active)==len({r["sha256"] for r in active}),"Duplicate active content")
    for r in active:
        expected_source={"training":"train","validation":"train","supplemental":"only_gradual","test":"test"}[r["role"]]
        require(r["source_split"]==expected_source,"Role/source mismatch")
        p=(DATA/r["relative_path"]).resolve()
        require(DATA.resolve() in p.parents and p.is_file() and p.stat().st_size>0,"Missing active video: "+str(p))
    splitmap={(r["source_split"],r["filename"]):r["role"] for r in split}
    windows=Counter()
    for r in rows(DATA/"manifests/development_window_index_v1.jsonl"):
        require(r["role"] in ("training","validation","supplemental")
                and splitmap[(r["source_split"],r["filename"])]==r["role"],"Window role mismatch")
        windows[r["role"]]+=1
    require(dict(windows)=={"training":162725,"validation":18049,"supplemental":45688},"Window index totals differ")
    print("PASS: dataset manifests, role separation and presence of all active videos",flush=True)
    return {"roles":dict(roles),"indexed_windows":dict(windows),"active_video_paths_checked":len(active),
            "full_video_payload_rehash":False,"test_annotation_content_used_for_selection":False}

def training_audit(cfg,meta,checked):
    sig=meta["training_signature"]
    verify("configs/training/full_24h_v1.json",sig["training_config_sha256"],checked)
    verify("configs/model/lightweight_sbd_v1.json",sig["architecture_sha256"],checked)
    for p,h in sig["code_sha256"].items(): verify(p,h,checked)
    for name in ("ffmpeg","ffprobe"):
        verify(Path.home()/".micromamba/envs/sbd-ml/bin"/name,sig[name],checked)
    metadata=load(RUN/"run_metadata.json")
    require(metadata==load(P12/"full_run_metadata.json") and metadata["signature"]==sig,"Training metadata mismatch")
    history=load(RUN/"history.json")
    require(history==load(P12/"full_history.json") and len(history)==8,"Training history changed")
    for i,r in enumerate(history,1):
        require(r["epoch"]==i and r["global_updates"]==i*10170
                and r["training"]["windows"]==162717 and r["validation"]["windows"]==18049,"Epoch inventory differs")
    for line in (P12/"checkpoint_sha256.txt").read_text().splitlines():
        h,p=line.split(maxsplit=1);verify(p,h,checked)
    for name,h in meta["artifacts"].items(): verify(CAP/name,h,checked)
    selection=load(P12/"selection.json")
    require(selection["status"]=="PASS" and selection["scope"]=="validation_only"
            and not selection["official_test_access"] and selection["selected"]["epoch"]==8
            and selection["selected_checkpoint"]==cfg["methods"]["M01"]["checkpoint"],"Selection mismatch")
    verify(CAP/"calibration/grid_results.json",selection["grid_sha256"],checked)
    verify(CAP/"calibration/selected_per_video.jsonl",selection["predictions_sha256"],checked)
    for method,name in (("B01","PySceneDetect"),("B02","TransNetV2")):
        m=cfg["methods"][method]
        impl=m["implementation"]
        p=EXTERNAL/name
        prov=verify_external(p,impl["external_commit"])
        require(prov["license_sha256"]==m["provenance"]["license_sha256"],"License hash mismatch")
        if method=="B02":
            for rel,h in impl["weights_sha256"].items(): verify(p/"inference/transnetv2-weights"/rel,h,checked)
        sel=load(check_ref(m["selection_evidence"]))
        for rel,h in sel["artifacts"].items():
            verify(Path("logs/evaluation/baseline_validation_v1")/method/rel,h,checked)
    print("PASS: original training signature, checkpoints, calibration archives and baseline sources",flush=True)
    return {"epochs":8,"optimizer_updates":81360,"selected_epoch":8,"checkpoint":selection["selected_checkpoint"],
            "training_signature":sig,"full_retraining_performed":False}

def result_audit(checked):
    official,inv,all_rows,h=inspect_inputs()
    checked.update(h)
    # Recompute the frozen metric results from archived predictions and references.
    totals={}
    for m in METHODS:
        t=[[0,0,0] for _ in range(3)]
        for r in all_rows[m]:
            x=typed_counts(r["predictions"],r["references"])
            a=counts(r["predictions"],r["references"])
            require(list(a)==r["type_agnostic_counts"]
                    and all(list(x[k])==r["typed_counts"][k] for k in (HARD,GRADUAL)),
                    "Per-video metric differs")
            for target,source in zip(t,(x[HARD],x[GRADUAL],a)):
                for i,n in enumerate(source): target[i]+=n
        totals[m]=event_summary(t)
        require(totals[m]==official["results"][m],"Official aggregate metrics differ")
    print("PASS: reproduced all 1,500 archived method/video metric records",flush=True)
    s16=load(E16/"summary.json")
    reconstructed,_,_=analyze(official,inv,all_rows,s16["near_gap_frames"])
    require(all(s16[k]==v for k,v in reconstructed.items()),"Phase 16 diagnostic regeneration differs")
    provenance=load(E16/"execution_provenance.json")
    for name,h in provenance["archived_evidence_sha256"].items(): verify(E16/name,h,checked)
    raw=Path("logs/evaluation/error_analysis_v1")
    for name,h in s16["artifacts_sha256"].items(): verify(raw/name,h,checked)
    verify(raw/"visual_review/case_review.zip",provenance["visual_review_zip_sha256"],checked)
    print("PASS: reproduced Phase 16 diagnostic statistics",flush=True)
    s15=load(E15/"summary.json")
    for m in METHODS:
        verify(E15/m/"result.json",s15["result_sha256"][m],checked)
        r=load(E15/m/"result.json")
        require(r==s15["results"][m] and len(r["rounds"])==3,"Efficiency archive mismatch")
        vals=[]
        for rd in r["rounds"]:
            samples=[x for x in r["per_video"] if x["repeat"]==rd["repeat"]]
            frames=sum(x["frames"] for x in samples)
            require(len(samples)==12 and frames==s15["frames_per_repeat"] and rd["seconds"]>0
                    and math.isclose(rd["seconds"],sum(x["seconds"] for x in samples),rel_tol=1e-10)
                    and math.isclose(rd["frames_per_second"],frames/rd["seconds"],rel_tol=1e-10),"Timing arithmetic mismatch")
            vals.append(rd["frames_per_second"])
        require(math.isclose(statistics.median(vals),r["throughput_fps"]["median"],rel_tol=1e-10),"Median mismatch")
    print("PASS: efficiency evidence and arithmetic; no new timings",flush=True)
    return {"official_results":totals,"official_videos":500,"diagnostics_reproduced":True,
            "efficiency_arithmetic_verified":True,"official_test_inference_repeated":False}

def environment_audit(sig,cfg):
    envs={}
    expected={"sbd-ml":{"numpy":"2.2.6"},
              "sbd-torch":{"numpy":sig["numpy"],"torch":sig["torch"]},
              "sbd-transnet-gpu":{"numpy":"1.26.4","tensorflow":"2.15.1"}}
    for name,versions in expected.items():
        prefix=Path.home()/".micromamba/envs"/name
        exe=prefix/"bin/python"
        env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1",CUDA_VISIBLE_DEVICES="")
        py=subprocess.check_output([str(exe),"--version"],env=env,universal_newlines=True).strip()
        packages=json.loads(subprocess.check_output([str(exe),"-m","pip","list","--format=json","--disable-pip-version-check"],env=env,universal_newlines=True))
        packages=sorted(packages,key=lambda x:x["name"].lower())
        pv={x["name"].lower().replace("_","-"):x["version"] for x in packages}
        require(all(pv.get(k)==v for k,v in versions.items()),"Environment version mismatch: "+name)
        if name=="sbd-torch":
            require(py==sig["python"],"Torch Python differs")
        records=[]
        for p in sorted((prefix/"conda-meta").glob("*.json")):
            r=load(p)
            if all(k in r for k in ("name","version","build")):
                records.append({k:r[k] for k in ("name","version","build")})
        require(records,"Conda package inventory unavailable: "+name)
        check=subprocess.run([str(exe),"-m","pip","check"],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,universal_newlines=True)
        # Keep dependency-check diagnostics even if inherited environments have conflicts.
        envs[name]={"python":py,"pip_packages":packages,"conda_packages":records,
                    "pip_check_returncode":check.returncode,"pip_check_output":check.stdout}
        print(name,py,"pip check:",check.returncode,flush=True)
    return envs

def main():
    require(not OUT.exists(),"Audit output already exists; choose a fresh local copy before retry")
    repo=repo_audit()
    checked={}
    for p,h in SOURCES.items(): verify(p,h,checked)
    cfg,meta=verify_freeze()
    data=dataset_audit(cfg,meta,checked)
    train=training_audit(cfg,meta,checked)
    results=result_audit(checked)
    environments=environment_audit(meta["training_signature"],cfg)
    env=dict(os.environ,PYTHONPATH=str(ROOT/"src"),PYTHONDONTWRITEBYTECODE="1")
    test=subprocess.run([sys.executable,"-m","unittest","discover","-s","tests/unit","-q"],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,universal_newlines=True)
    print(test.stdout,end="",flush=True)
    require(test.returncode==0 and re.search(r"Ran 195 tests",test.stdout) and re.search(r"^OK\s*$",test.stdout,re.M),"Regression failed")
    ref=subprocess.run([sys.executable,"scripts/evaluation/validate_event_reference.py"],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,universal_newlines=True)
    require(ref.returncode==0 and "1620 cases" in ref.stdout,"Event reference validation failed")
    print(ref.stdout,end="",flush=True)
    OUT.mkdir(parents=True,exist_ok=False)
    write(OUT/"repository_inventory.json",repo)
    write(OUT/"environments.json",environments)
    (OUT/"regression.txt").write_text(test.stdout+ref.stdout)
    summary={"status":"PASS","scope":"archive_audit_no_inference","audit_head":repo["audit_head"],
             "job_id":os.environ.get("SLURM_JOB_ID"),"dataset":data,"training":train,"results":results,
             "tracked_files":repo["tracked_file_count"],"python_files_parsed":repo["python_files_parsed"],
             "shell_files_parsed":repo["shell_files_parsed"],"cross_environment_pip_checks":{k:v["pip_check_returncode"] for k,v in environments.items()},
             "regression_tests_passed":195,"event_reference_cases_passed":1620,
             "verified_sha256":checked,"new_tool_sha256":{p:sha(p) for p in NEW_FILES},
             "artifacts_sha256":{p.name:sha(p) for p in OUT.iterdir()},
             "reservations":["No environment rebuild or full training replay.",
                             "Active paths and pinned manifests checked, not all video payloads rehashed.",
                             "Archived test metrics recomputed; no new official-test inference.",
                             "Environment inventory is a snapshot, not an independently tested lockfile."]}
    write(OUT/"summary.json",summary)
    print("SAVED:",OUT/"summary.json","SHA256:",sha(OUT/"summary.json"),flush=True)
    print("PASS: Phase 17 archive audit complete",flush=True)

if __name__=="__main__": main()
