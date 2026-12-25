"""Measure fixed detectors on a deterministic development-only efficiency sample."""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import socket
import statistics
import time

import numpy as np

from run_common_benchmark import (
    ROOT, METHODS, verify_freeze, Lightweight, PySceneBaseline, TransNetBaseline,
    validate_events, coordinates, public_inventory, check_ref, gpu_memory,
    require, verified, sha, read_json, write_json, validation_inventory,
)

PROTOCOL = ROOT/"configs/evaluation/efficiency_protocol_v1.json"
OUTPUT = ROOT/"logs/evaluation/efficiency_v1"
COMPLEXITY = ROOT/"configs/model/model_complexity_v1.json"
FROZEN = ROOT/"configs/evaluation/common_benchmark_v1.json"


def digest_json(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def select_sample(videos, seed=42):
    require(len(videos) >= 12 and len({v["id"] for v in videos}) == len(videos),
            "Need distinct validation videos")
    ordered = sorted(videos, key=lambda x:(x["frame_count"],x["filename"]))
    chosen = []
    for q in range(4):
        members = ordered[q*len(ordered)//4:(q+1)*len(ordered)//4]
        ranked = sorted(members, key=lambda v:(digest_json([seed,v["source_split"],v["filename"]]), v["filename"]))
        require(len(ranked) >= 3, "Incomplete quartile")
        chosen.extend(ranked[:3])
    return sorted(chosen, key=lambda v:v["filename"])


def stats(values):
    require(values and all(math.isfinite(x) and x >= 0 for x in values),"Invalid timing data")
    return {"median":statistics.median(values), "minimum":min(values), "maximum":max(values),
            "mean":statistics.mean(values), "sample_std":statistics.stdev(values) if len(values)>1 else 0.0}


def environment():
    cpu = next((line.split(":",1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), None)
    return {"hostname":socket.gethostname(), "cpu":cpu, "affinity":sorted(os.sched_getaffinity(0)),
            "slurm_job_id":os.environ.get("SLURM_JOB_ID"),
            "slurm_cpus_per_task":os.environ.get("SLURM_CPUS_PER_TASK"),
            "cuda_visible_devices":os.environ.get("CUDA_VISIBLE_DEVICES")}


def reset_memory(model):
    if isinstance(model,Lightweight):
        model.torch.cuda.synchronize()
        model.torch.cuda.reset_peak_memory_stats()
        return True
    if isinstance(model,TransNetBaseline):
        try:
            model.tf.config.experimental.reset_memory_stats("GPU:0")
            return True
        except (ValueError,RuntimeError,AttributeError):
            return False
    return None


def model_inventory(model, method, cfg):
    if method == "B01":
        return {"trainable_parameters":0,"parameter_tensors":0,"neural_weights":False,
                "complexity_note":"Non-neural content-change detector; neural MAC/FLOP count is not applicable."}
    if method == "M01":
        verified(COMPLEXITY,"07e331e9fd5d52dec556aa23cb552a1f7e81051d18784f02974a5cbcac7aef2d")
        params = list(model.model.parameters())
        state = model.model.state_dict()
        n = sum(p.numel() for p in params if p.requires_grad)
        require(n == 183474,"Unexpected trainable parameter count")
        return {"trainable_parameters":n,"total_parameters":sum(p.numel() for p in params),
                "parameter_tensor_bytes":sum(p.numel()*p.element_size() for p in params),
                "state_tensor_bytes":sum(t.numel()*t.element_size() for t in state.values()),
                "checkpoint_container_bytes_includes_optimizer":check_ref(cfg["checkpoint"]).stat().st_size,
                "analytic_mac_per_256_window":893943808,
                "analytic_flop_per_256_window":1787887616,
                "analytic_mac_per_full_emitted_core_frame":893943808/131,
                "analytic_flop_per_full_emitted_core_frame":1787887616/131,
                "complexity_note":"Pinned convolution/linear estimate, excludes non-MAC operations and decoding."}
    # SavedModel exports differ in which variable collections they expose. Do not
    # infer trainability from checkpoint key naming or count metadata as parameters.
    tf = model.tf
    loaded = getattr(model.model,"_model",None)
    if loaded is None:
        loaded = getattr(model.model,"model",None)
    variables = getattr(loaded,"variables",None)
    trainable = getattr(loaded,"trainable_variables",None)
    root = Path.home()/"projects/shot-boundary-detection/external/TransNetV2/inference/transnetv2-weights"
    entries = [{"name":name,"shape":list(shape)} for name,shape in
               tf.train.list_variables(str(root/"variables/variables"))]
    result = {"saved_model_container_bytes":sum((root/name).stat().st_size for name in cfg["implementation"]["weights_sha256"]),
              "checkpoint_tensor_inventory":entries,
              "trainable_parameters":None,"total_saved_model_variable_elements":None,
              "saved_model_variable_tensor_bytes":None,
              "complexity_note":"No equivalent audited analytical MAC/FLOP count established; synthetic runtime measured separately."}
    def unique(xs):
        return list({id(v):v for v in xs}.values())
    if variables is not None:
        vs = unique(variables)
        result["total_saved_model_variable_elements"] = sum(math.prod(v.shape.as_list()) for v in vs)
        result["saved_model_variable_tensor_bytes"] = sum(math.prod(v.shape.as_list())*v.dtype.size for v in vs)
        result["saved_model_variables"] = [{"name":v.name,"shape":v.shape.as_list(),"dtype":v.dtype.name,
                                            "trainable":bool(v.trainable)} for v in vs]
    if trainable is not None:
        result["trainable_parameters"] = sum(math.prod(v.shape.as_list()) for v in unique(trainable))
    # A missing variable collection is explicitly represented by null.
    return result


def synthetic(model, method, proto):
    if method == "B01":
        return []
    results = []
    for batch in proto["M01_batches"] if method=="M01" else proto["B02_batches"]:
        rng = np.random.default_rng(proto["seed"])
        if method=="M01":
            torch = model.torch
            frames = rng.integers(0,256,(batch,256,3,36,64),dtype=np.uint8)
            mask = np.ones((batch,256),dtype=bool)
            indices = np.broadcast_to(np.arange(256,dtype=np.int64),(batch,256)).copy()
            def call():
                with torch.inference_mode():
                    p = model.model(*(torch.from_numpy(a).to("cuda") for a in (frames,mask,indices)))
                    return p.sigmoid().cpu().numpy()
            positions,core = 256,131
        else:
            frames = rng.integers(0,256,(batch,100,27,48,3),dtype=np.uint8)
            def call():
                with model.tf.device("/GPU:0"):
                    return [x.numpy() for x in model.model.predict_raw(frames)]
            positions,core = 100,50
        for _ in range(proto["warmup_calls"]):
            call()
        reset = reset_memory(model)
        calls = []
        for _ in range(proto["timed_calls"]):
            start = time.perf_counter()
            out = call()
            calls.append(time.perf_counter()-start)
            require(all(np.isfinite(a).all() for a in (out if isinstance(out,list) else [out])),
                    "Nonfinite synthetic output")
        results.append({"batch_size":batch,"input_positions_per_window":positions,
                        "emitted_core_positions_per_window":core,"seconds":calls,
                        "latency_seconds":stats(calls),
                        "nominal_core_frames_per_second":batch*core/statistics.median(calls),
                        "gpu_peak":gpu_memory(model),"gpu_peak_reset":reset})
    return results


def run_method(args, cfg, meta, proto, videos):
    method = args.method
    d = OUTPUT/method
    require(not d.exists(),"Output exists: "+str(d))
    require(args.ffmpeg and args.ffprobe,"Decoder paths required")
    verified(args.ffmpeg,meta["training_signature"]["ffmpeg"])
    verified(args.ffprobe,meta["training_signature"]["ffprobe"])
    for v in videos:
        require(v["source_split"]=="train","Non-development sample")
        verified(v["path"],v["content_sha256"])
    m = cfg["methods"][method]
    start = time.perf_counter()
    if method=="B01":
        # Direct selected-threshold path avoids the extra calibration replay.
        local = copy.deepcopy(m["implementation"])
        local["default_threshold"] = m["selected_threshold"]
        model = PySceneBaseline(local,args.ffmpeg,args.ffprobe)
    elif method=="B02":
        model = TransNetBaseline(m["implementation"],args.ffmpeg)
        require("V100" in model.provenance["gpu"]["device_name"],"Expected V100")
    else:
        model = Lightweight(m,meta,args.ffmpeg,args.ffprobe)
        require("V100" in model.provenance["gpu"],"Expected V100")
    if method!="M01":
        require(all(model.provenance[k]==v for k,v in m["provenance"].items() if k!="gpu"),
                "Baseline provenance mismatch")
        require(np.__version__==read_json(check_ref(m["selection_evidence"]))["numpy"],"NumPy mismatch")
    init_seconds = time.perf_counter()-start
    # Timing uses actual frozen inference routes, without reference scoring.
    def one(video):
        t = time.perf_counter()
        scores,direct = model.capture(video)
        events = direct if method=="B01" else model.events(scores,m.get("selected_threshold"))
        secs = time.perf_counter()-t
        require(len(scores)==video["frame_count"] and np.isfinite(scores).all(),"Invalid score coverage")
        validate_events(events,video["frame_count"])
        if method=="B01":
            require(events==model.replay(scores,m["selected_threshold"]),"Direct/replay differs")
        return secs, digest_json(coordinates(events))
    warmup = sorted(videos,key=lambda v:(v["frame_count"],v["filename"]))[len(videos)//2]
    one(warmup)
    reset = reset_memory(model)
    rows, rounds, stable = [], [], {}
    n = sum(v["frame_count"] for v in videos)
    for rep in range(proto["real_video"]["repetitions"]):
        offset = (4*rep)%len(videos)
        seconds = []
        for video in videos[offset:]+videos[:offset]:
            elapsed,digest = one(video)
            require(stable.setdefault(video["id"],digest)==digest,"Repeated events differ")
            seconds.append(elapsed)
            rows.append({"repeat":rep+1,"id":video["id"],"frames":video["frame_count"],
                         "seconds":elapsed,"event_coordinates_sha256":digest})
        total = sum(seconds)
        rounds.append({"repeat":rep+1,"seconds":total,"frames_per_second":n/total})
        print(method,"repeat",rep+1,"frames",n,"seconds",round(total,3),flush=True)
    operational_peak = gpu_memory(model)
    cpu_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    child_peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss/1024
    result = {"status":"PASS","method":method,"scope":"validation_efficiency_only","official_test_access":False,
              "protocol_sha256":sha(PROTOCOL),"frozen_config_sha256":sha(FROZEN),
              "inventory":public_inventory(videos),"inventory_sha256":digest_json(public_inventory(videos)),
              "environment":environment(),"provenance":model.provenance,"model_initialization_seconds":init_seconds,
              "warmup_video_id":warmup["id"],"rounds":rounds,"per_video":rows,
              "throughput_fps":stats([r["frames_per_second"] for r in rounds]),
              "round_seconds":stats([r["seconds"] for r in rounds]),
              "video_latency_seconds":stats([r["seconds"] for r in rows]),
              "operational_gpu_peak":operational_peak,"operational_gpu_peak_reset":reset,
              "process_peak_rss_mib":cpu_peak,"child_peak_rss_mib":child_peak,
              "model_inventory":model_inventory(model,method,m),
              "synthetic":synthetic(model,method,proto["synthetic"])}
    d.mkdir(parents=True,exist_ok=False)
    write_json(d/"result.json",result)
    print("PASS:",method,"efficiency measurement")

def summarize(videos):
    results = {m:read_json(OUTPUT/m/"result.json") for m in METHODS}
    inv = public_inventory(videos)
    for m,r in results.items():
        require(r["status"]=="PASS" and r["method"]==m and r["official_test_access"] is False
                and r["scope"]=="validation_efficiency_only"
                and r["inventory"]==inv and r["inventory_sha256"]==digest_json(inv)
                and r["protocol_sha256"]==sha(PROTOCOL) and r["frozen_config_sha256"]==sha(FROZEN)
                and len(r["rounds"])==3 and len(r["per_video"])==36,
                "Measurement provenance mismatch: "+m)
    b,m = results["B02"]["environment"],results["M01"]["environment"]
    require(b["hostname"]==m["hostname"] and b["slurm_job_id"]==m["slurm_job_id"]
            and b["slurm_job_id"] is not None and b["cuda_visible_devices"]==m["cuda_visible_devices"],
            "Neural measurements did not share one sequential GPU allocation")
    path = OUTPUT/"summary.json"
    require(not path.exists(),"Summary already exists")
    summary = {"status":"PASS","scope":"validation_efficiency_only","official_test_access":False,
               "protocol_sha256":sha(PROTOCOL),"frozen_config_sha256":sha(FROZEN),
               "videos":len(videos),"frames_per_repeat":sum(v["frame_count"] for v in videos),
               "inventory_sha256":digest_json(inv),
               "results":results,"result_sha256":{m:sha(OUTPUT/m/"result.json") for m in METHODS},
               "limitations":["CPU B01 vs GPU B02/M01 are different deployment resources.",
                              "Same V100 allocation for neural methods, no node exclusivity or counterbalanced method order.",
                              "Repeated timings include warm OS caches; no disk-cache manipulation.",
                              "Allocator and process RSS peaks are framework/process specific.",
                              "Synthetic forward timings include transfers; not kernel-only timing."]}
    write_json(path,summary)
    for m,r in results.items():
        print(m,"median FPS",round(r["throughput_fps"]["median"],2),
              "range",round(r["throughput_fps"]["minimum"],2),round(r["throughput_fps"]["maximum"],2))
    print("PASS: common efficiency summary")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method",required=True,choices=(*METHODS,"summary"))
    parser.add_argument("--dataset-root",type=Path,required=True)
    parser.add_argument("--ffmpeg")
    parser.add_argument("--ffprobe")
    args = parser.parse_args()
    require(Path.cwd().resolve()==ROOT,"Run from repo root")
    proto = read_json(PROTOCOL)
    require(proto["scope"]=="validation_efficiency_only" and proto["official_test_access"] is False
            and proto["frozen_config_sha256"]==sha(FROZEN)
            and proto["real_video"]["repetitions"]==3 and proto["sampling"]["seed"]==42,
            "Unexpected efficiency protocol")
    cfg,meta = verify_freeze()
    all_videos,_ = validation_inventory(args.dataset_root)
    videos = select_sample(all_videos,proto["sampling"]["seed"])
    require(len(videos)==12,"Unexpected sample")
    if args.method=="summary":
        summarize(videos)
    else:
        run_method(args,cfg,meta,proto,videos)

if __name__=="__main__":
    main()
