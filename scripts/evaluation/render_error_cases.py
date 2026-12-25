#!/usr/bin/env python3
"""Read-only qualitative review of the six preselected Phase 16 cases."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HEAD = "aad2bc95a0eced824c38189446c292241c6e227d"
SUMMARY = Path("logs/evaluation/error_analysis_v1/summary.json")
S_SHA = "687d70cdbf25ab4bf966b092e042a4f8a89210eabf83f9d3c964175fdda23ee5"
FROZEN = Path("configs/evaluation/common_benchmark_v1.json")
F_SHA = "941aa442bd6d19cfecea341f768890b243f34c27c663e195fb16a77876617299"
OFFICIAL = Path("docs/evidence/phase14/official_test/summary.json")
O_SHA = "58a9ddf60190c196cbd8c1c09ca1c64632d8896cde2a6bdef90fe3aaaf85afad"
INVENTORY = Path("logs/evaluation/common_benchmark_v1/official_test/M01/inventory.json")
OUT = Path("logs/evaluation/error_analysis_v1/visual_review")
W,H = 320,180


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def verify(path, expected):
    require(sha(path)==expected,"Checksum mismatch: "+str(path))


def load(path):
    return json.loads(Path(path).read_text())


def exact_frames(ffmpeg,path,start,end):
    n=end-start+1
    # select uses decoded display-order indices; no timestamp seeking.
    vf=("select=between(n\\,%d\\,%d),"
        "scale=%d:%d:force_original_aspect_ratio=decrease:force_divisible_by=2,"
        "pad=%d:%d:(ow-iw)/2:(oh-ih)/2,setsar=1" % (start,end,W,H,W,H))
    cmd=[str(ffmpeg),"-nostdin","-v","error","-threads","2","-i",str(path),
         "-map","0:v:0","-an","-sn","-dn","-filter_threads","1","-vf",vf,
         "-frames:v",str(n),"-fps_mode","passthrough","-pix_fmt","rgb24",
         "-f","rawvideo","-threads","1","pipe:1"]
    run=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True)
    require(len(run.stdout)==n*H*W*3,"Incorrect decoded frame count: "+str(path))
    return np.frombuffer(run.stdout,dtype=np.uint8).reshape(n,H,W,3)


def event_text(events):
    if not events:
        return "none"
    return ", ".join("%s [%d,%d]"%("H" if e["type"]=="hard_cut" else "G",e["begin"],e["end"])
                     for e in events)


def contact_sheet(path, label, case, frames):
    start,end=case["window"]
    n=len(frames)
    cols=7
    rows=(n+cols-1)//cols
    fig,axes=plt.subplots(rows,cols,figsize=(17,2.0*rows+2.2),squeeze=False)
    fig.patch.set_facecolor("white")
    a=case["anchor"]
    fig.suptitle(label.replace("_"," ")+f" | {case['id']} | {case['filename']}",
                 fontsize=17,fontweight="bold",y=.99)
    fig.text(.025,.955,f"Anchor {case['anchor_source']}: {event_text([a])}. "
             "Every decoded frame in the preselected window is shown; orange border marks anchor.",
             fontsize=10)
    # Wrap separate lanes to retain readability.
    fig.text(.025,.932,"Reference: "+event_text(case["references"])+"\n"+
             "B01: "+event_text(case["predictions"]["B01"])+"    |    B02: "+event_text(case["predictions"]["B02"])+"\n"+
             "M01: "+event_text(case["predictions"]["M01"]),
             fontsize=10,va="top",linespacing=1.5)
    for i,ax in enumerate(axes.flat):
        ax.set_xticks([]);ax.set_yticks([])
        if i>=n:
            ax.axis("off")
            continue
        index=start+i
        ax.imshow(frames[i])
        ax.set_title(str(index),fontsize=10,pad=3)
        for spine in ax.spines.values():
            spine.set_color("#e47724" if a["begin"]<=index<=a["end"] else "#d2d6da")
            spine.set_linewidth(2.5 if a["begin"]<=index<=a["end"] else .7)
    fig.subplots_adjust(left=.025,right=.975,bottom=.025,top=.88,wspace=.10,hspace=.22)
    fig.savefig(path,dpi=160,pil_kwargs={"quality":92})
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root",type=Path,default=Path.home()/"datasets/clipshots")
    parser.add_argument("--ffmpeg",type=Path,default=Path.home()/".micromamba/envs/sbd-ml/bin/ffmpeg")
    args=parser.parse_args()
    require(subprocess.check_output(["git","rev-parse","HEAD"],universal_newlines=True).strip()==HEAD,
            "Unexpected repository checkpoint")
    require(not subprocess.check_output(["git","status","--porcelain","--untracked-files=no"]).strip(),
            "Tracked changes present")
    require(not OUT.exists(),"Visual review already exists; preserve evidence before retry")
    verify(SUMMARY,S_SHA);verify(FROZEN,F_SHA);verify(OFFICIAL,O_SHA)
    s=load(SUMMARY);official=load(OFFICIAL);cfg=load(FROZEN)
    require(s["status"]=="PASS" and s["new_inference"] is False
            and s["threshold_optimization"] is False and len(s["cases"])==6,
            "Unexpected diagnostic case selection")
    verify(INVENTORY,official["runs"]["M01"]["inventory_sha256"])
    inv={v["id"]:v for v in load(INVENTORY)}
    manifest=args.dataset_root/"manifests/development_split_v1.jsonl"
    verify(manifest,cfg["development_artifact_sha256"]["manifests/development_split_v1.jsonl"])
    records={r["filename"]:r for r in (json.loads(x) for x in manifest.read_text().splitlines() if x.strip())
             if r["role"]=="test"}
    decoder=args.ffmpeg.resolve()
    require(decoder.is_file(),"FFmpeg executable missing")
    # Verify exactly the decoder executable pinned by the trained runtime.
    meta_path=Path(cfg["validation_inventory"]["capture_metadata"]["path"])
    verify(meta_path,cfg["validation_inventory"]["capture_metadata"]["sha256"])
    verify(decoder,load(meta_path)["training_signature"]["ffmpeg"])
    verified={}
    rendered={}
    OUT.mkdir(parents=True,exist_ok=False)
    for name,c in sorted(s["cases"].items()):
        v=inv[c["id"]];r=records[c["filename"]]
        require(v["filename"]==c["filename"] and v["content_sha256"]==r["sha256"]
                and v["frame_count"]==r["decoded_frames"] and r["source_split"]=="test",
                "Case inventory mismatch")
        path=(args.dataset_root/r["relative_path"]).resolve()
        require(args.dataset_root.resolve() in path.parents,"Unsafe video path")
        if path not in verified:
            verify(path,r["sha256"]);verified[path]=r["sha256"]
        start,end=c["window"]
        require(0<=start<=c["anchor"]["begin"]<c["anchor"]["end"]<=end<v["frame_count"],
                "Case window invalid")
        frames=exact_frames(decoder,path,start,end)
        image=OUT/(name+".jpg")
        contact_sheet(image,name,c,frames)
        rendered[name]={"case":c,"source_video_sha256":r["sha256"],"frame_count":len(frames),
                        "image":image.name,"sha256":sha(image)}
        print("PASS:",name,c["id"],f"frames {start}-{end}",flush=True)
    metadata={"status":"PASS","scope":"posthoc_qualitative_review_only","new_inference":False,
              "threshold_optimization":False,"source_error_summary_sha256":S_SHA,
              "ffmpeg_sha256":sha(decoder),"renderer_sha256":sha(Path(__file__)),
              "thumbnail_dimensions":[H,W],"cases":rendered,
              "note":"Display thumbnails; original decoded frame indices, no timestamp seeking; no audio. Visual interpretation not automated."}
    with (OUT/"review_metadata.json").open("x") as f:
        json.dump(metadata,f,sort_keys=True,indent=2);f.write("\n")
    bundle=OUT/"case_review.zip"
    with zipfile.ZipFile(bundle,"x",compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(OUT.iterdir()):
            if p!=bundle:
                z.write(p,p.name)
    print("SAVED:",bundle)
    print("SHA256:",sha(bundle))
    print("PASS: review bundle ready; no inference or tuning")


if __name__=="__main__":
    main()
