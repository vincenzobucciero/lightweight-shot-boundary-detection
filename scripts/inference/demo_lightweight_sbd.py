"""Reproduce the frozen M01 detector on the predetermined Phase 08 validation video."""
import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import cv2

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"scripts/evaluation"))
from run_common_benchmark import (verify_freeze, Lightweight, smoke_reference,
    validate_events, coordinates, sha, verified, require, write_json)
from calibrate_baselines import validation_inventory
from shot_detection.data.video import probe_video, iter_decoded_frames
from shot_detection.evaluation.event_metrics import HARD, GRADUAL, typed_counts

FILENAME="z6sDFFmSosetVMI1Jn4NVQ__.mp4"
WIDTH=640
HEIGHT=432
VIDEO_H=360
PLAYBACK_FPS=25
FROZEN_SHA="941aa442bd6d19cfecea341f768890b243f34c27c663e195fb16a77876617299"

def label_activity(events,n):
    active=np.zeros((n,2),dtype=bool)
    for e in events:
        k=0 if e["type"]==HARD else 1
        active[e["begin"]+1:e["end"]+1,k]=True
    return active

def chart(path,scores,events,refs,m,filename):
    """Readable, dependency-free probability figure using the existing OpenCV."""
    w,h=1600,920
    canvas=np.full((h,w,3),255,np.uint8)
    font=cv2.FONT_HERSHEY_SIMPLEX
    blue=(174,91,39); orange=(37,109,218); gray=(80,80,80)
    left,right=130,1540
    n=len(scores)
    def text(t,x,y,size=.65,color=(40,40,40),th=1):
        cv2.putText(canvas,t,(x,y),font,size,color,th,cv2.LINE_AA)
    def xpos(i): return int(round(left+(right-left)*i/max(1,n-1)))
    text("Frozen Lightweight SBD - validation demonstration",36,42,1.05,th=2)
    text(filename,36,77,.67,gray)
    for k,(top,bottom,color,title,threshold) in enumerate((
        (128,347,blue,"Hard-cut probability",m["hard_threshold"]),
        (416,635,orange,"Gradual-transition probability",m["gradual_threshold"]))):
        text(title,36,top-16,.73,color,2)
        def ypos(v): return int(round(bottom-v*(bottom-top)))
        for v in (0.,.25,.5,.75,1.):
            y=ypos(v)
            cv2.line(canvas,(left,y),(right,y),(225,225,225),1)
            text(f"{v:.2f}",64,y+5,.50,gray)
        for i in range(0,n,100):
            x=xpos(i);cv2.line(canvas,(x,top),(x,bottom),(235,235,235),1)
        yy=ypos(threshold)
        for x in range(left,right,18):
            cv2.line(canvas,(x,yy),(min(x+10,right),yy),gray,1)
        text(f"Frozen threshold {threshold:.2f}",right-300,top-16,.58,gray)
        points=np.array([[xpos(i),ypos(float(v))] for i,v in enumerate(scores[:,k])],dtype=np.int32)
        cv2.polylines(canvas,[points],False,color,2,cv2.LINE_AA)
        cv2.line(canvas,(left,top),(left,bottom),gray,1)
        cv2.line(canvas,(left,bottom),(right,bottom),gray,1)
    text("Closed event intervals",36,684,.73,th=2)
    for y,group,title in ((720,refs,"Reference"),(772,events,"Prediction")):
        text(title,20,y+5,.53,gray)
        cv2.line(canvas,(left,y),(right,y),(220,220,220),1)
        for event in group:
            color=blue if event["type"]==HARD else orange
            x1,x2=xpos(event["begin"]),xpos(event["end"])
            cv2.line(canvas,(x1,y),(max(x1+2,x2),y),color,6,cv2.LINE_AA)
    for i in range(0,n,100):
        x=xpos(i);cv2.line(canvas,(x,790),(x,798),gray,1);text(str(i),x-14,821,.48,gray)
    text("Decoded frame index (zero based)",590,855,.66,gray)
    text("Blue: hard cut",36,893,.6,blue,2)
    text("Orange: gradual transition",250,893,.6,orange,2)
    text("One fixed validation video; not an independent benchmark.",800,893,.55,gray)
    require(cv2.imwrite(str(path),canvas),"Probability figure write failed")

def render(path,video,scores,events,ffmpeg,ffprobe):
    """Silent, frame-index-preserving visual demo. Playback at fixed 25 fps."""
    enc=subprocess.check_output([ffmpeg,"-hide_banner","-encoders"],stderr=subprocess.STDOUT,universal_newlines=True)
    codec="libx264" if any(" libx264 " in line for line in enc.splitlines()) else "mpeg4"
    cmd=[ffmpeg,"-hide_banner","-loglevel","error","-nostdin","-n","-f","rawvideo","-pix_fmt","rgb24",
         "-s",f"{WIDTH}x{HEIGHT}","-r",str(PLAYBACK_FPS),"-i","pipe:0","-an","-threads","2","-c:v",codec]
    cmd+=(["-preset","fast","-crf","23"] if codec=="libx264" else ["-q:v","4"])
    cmd+=["-pix_fmt","yuv420p","-movflags","+faststart",str(path)]
    activity=label_activity(events,len(scores))
    geometry=probe_video(video["path"],ffprobe=ffprobe)
    p=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    count=0
    try:
        with closing(iter_decoded_frames(video["path"],geometry,video["frame_count"],ffmpeg=ffmpeg)) as frames:
            for i,rgb in enumerate(frames):
                require(i<len(scores),"Too many demo frames")
                h,w=rgb.shape[:2];scale=min(WIDTH/w,VIDEO_H/h)
                rw,rh=max(1,round(w*scale)),max(1,round(h*scale))
                resized=cv2.resize(rgb,(rw,rh),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)
                canvas=np.zeros((HEIGHT,WIDTH,3),np.uint8)
                y=(VIDEO_H-rh)//2; x=(WIDTH-rw)//2
                canvas[y:y+rh,x:x+rw]=resized
                canvas[VIDEO_H:]=(20,25,36)
                font=cv2.FONT_HERSHEY_SIMPLEX
                cv2.putText(canvas,f"Lightweight SBD   |   Frame {i+1}/{len(scores)}   (index {i})",(12,VIDEO_H+20),font,.48,(240,240,240),1,cv2.LINE_AA)
                for k,xx,color,title in ((0,12,(80,157,255),"Hard"),(1,328,(255,145,67),"Gradual")):
                    cv2.putText(canvas,f"{title}: {scores[i,k]:.3f}",(xx,VIDEO_H+42),font,.48,color,1,cv2.LINE_AA)
                    cv2.rectangle(canvas,(xx,VIDEO_H+50),(xx+180,VIDEO_H+58),(56,65,81),-1)
                    cv2.rectangle(canvas,(xx,VIDEO_H+50),(xx+int(180*scores[i,k]),VIDEO_H+58),color,-1)
                    if activity[i,k]:
                        cv2.putText(canvas,"DETECTED",(xx+186,VIDEO_H+57),font,.38,color,1,cv2.LINE_AA)
                p.stdin.write(canvas.tobytes());count+=1
        p.stdin.close()
        require(p.wait()==0,"Video encoding failed")
    except BaseException:
        if p.stdin and not p.stdin.closed:
            try: p.stdin.close()
            except BrokenPipeError: pass
        if p.poll() is None: p.terminate()
        p.wait()
        raise
    require(count==len(scores),"Demo frame coverage differs")
    info=json.loads(subprocess.check_output([ffprobe,"-v","error","-count_frames","-show_entries",
        "stream=codec_name,codec_type,width,height,avg_frame_rate,nb_read_frames","-of","json",str(path)],universal_newlines=True))
    require(len(info["streams"])==1,"Unexpected demo audio or additional streams")
    stream=info["streams"][0]
    require(stream["codec_type"]=="video" and int(stream["nb_read_frames"])==count
            and stream["width"]==WIDTH and stream["height"]==HEIGHT,"Encoded demo verification failed")
    return {"frames":count,"codec":stream["codec_name"],"playback_fps":PLAYBACK_FPS,"audio":False,
            "note":"Frame index preserved; playback at fixed 25 fps is illustrative, not original VFR timestamps."}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root",type=Path,default=Path.home()/"datasets/clipshots")
    parser.add_argument("--output",type=Path,default=ROOT/"logs/evaluation/final_validation_v1/demo")
    parser.add_argument("--ffmpeg",default=str(Path.home()/".micromamba/envs/sbd-ml/bin/ffmpeg"))
    parser.add_argument("--ffprobe",default=str(Path.home()/".micromamba/envs/sbd-ml/bin/ffprobe"))
    args=parser.parse_args()
    require(Path.cwd().resolve()==ROOT and not args.output.exists(),"Run from root with unused output directory")
    verified(ROOT/"configs/evaluation/common_benchmark_v1.json",FROZEN_SHA)
    cfg,meta=verify_freeze()
    verified(args.ffmpeg,meta["training_signature"]["ffmpeg"])
    verified(args.ffprobe,meta["training_signature"]["ffprobe"])
    videos,_=validation_inventory(args.dataset_root)
    targets=[v for v in videos if v["filename"]==FILENAME]
    require(len(targets)==1,"Predetermined Phase 08 video missing")
    v=targets[0]
    require(v["source_split"]=="train" and v["frame_count"]==1128,"Unexpected demo membership")
    verified(v["path"],v["content_sha256"])
    m=cfg["methods"]["M01"]
    model=Lightweight(m,meta,args.ffmpeg,args.ffprobe)
    t=time.perf_counter()
    # Frozen inference has empty targets internally; references are used only for diagnostics after prediction.
    scores,_=model.capture(v)
    events=model.events(scores)
    elapsed=time.perf_counter()-t
    require(scores.shape==(1128,2) and np.isfinite(scores).all(),"Unexpected demo probabilities")
    validate_events(events,len(scores))
    archive,ref=smoke_reference("M01",cfg,meta)
    try:
        previous=archive[v["id"]]
        require(previous.shape==scores.shape and np.allclose(scores,previous,rtol=1e-4,atol=5e-5),"Archived probability replay differs")
        error=float(np.max(np.abs(previous-scores)))
        require(coordinates(events)==coordinates(ref[v["id"]]["predictions"]),"Archived event replay differs")
    finally: archive.close()
    print("PASS: fixed validation video inference; replay max absolute error",error,flush=True)
    args.output.mkdir(parents=True,exist_ok=False)
    write_json(args.output/"events.json",{"id":v["id"],"filename":v["filename"],"frames":len(scores),"predictions":events})
    np.save(args.output/"probabilities.npy",scores,allow_pickle=False)
    chart(args.output/"probability_timeline.png",scores,events,v["references"],m,FILENAME)
    media=render(args.output/"demonstration.mp4",v,scores,events,args.ffmpeg,args.ffprobe)
    result={"status":"PASS","scope":"validation_only","official_test_access":False,"threshold_optimization":False,
            "video":{"id":v["id"],"filename":v["filename"],"frames":len(scores),"source_split":"train","sha256":v["content_sha256"]},
            "frozen_config_sha256":FROZEN_SHA,"checkpoint":m["checkpoint"],"model_provenance":model.provenance,
            "selected_thresholds":{"hard":m["hard_threshold"],"gradual":m["gradual_threshold"],"maximum_merge_gap":m["maximum_merge_gap"]},
            "probability_replay_max_abs_error":error,"event_coordinates_identical":True,
            "typed_counts":typed_counts(events,v["references"]),"predicted_event_count":len(events),
            "reference_event_count":len(v["references"]),"inference_seconds":elapsed,
            "render":media,"job_id":os.environ.get("SLURM_JOB_ID"),
            "artifacts_sha256":{p.name:sha(p) for p in args.output.iterdir()},
            "runner_sha256":sha(Path(__file__)),
            "interpretation":"Single preselected validation illustration, not an independent accuracy or efficiency benchmark."}
    write_json(args.output/"summary.json",result)
    print("SAVED:",args.output/"summary.json","SHA256:",sha(args.output/"summary.json"),flush=True)
    print("PASS: Phase 17 validation demonstration",flush=True)

if __name__=="__main__": main()
