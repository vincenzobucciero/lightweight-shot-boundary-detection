"""Descriptive post-hoc diagnostics from immutable Phase 14 evidence only."""
from collections import Counter, deque
import csv
import hashlib
import json
from pathlib import Path
import statistics
import subprocess

from shot_detection.evaluation.event_metrics import HARD, GRADUAL, counts, metrics, typed_counts

METHODS = ("B01", "B02", "M01")
KINDS = (HARD, GRADUAL)
HEAD = "aad2bc95a0eced824c38189446c292241c6e227d"
OFFICIAL = Path("docs/evidence/phase14/official_test/summary.json")
BASE = Path("logs/evaluation/common_benchmark_v1/official_test")
OUT = Path("logs/evaluation/error_analysis_v1")
PROTOCOL = Path("configs/evaluation/error_analysis_v1.json")
FROZEN = Path("configs/evaluation/common_benchmark_v1.json")
SHA = "58a9ddf60190c196cbd8c1c09ca1c64632d8896cde2a6bdef90fe3aaaf85afad"
FROZEN_SHA = "941aa442bd6d19cfecea341f768890b243f34c27c663e195fb16a77876617299"
REASONS = ("same_type_overlap_unmatched", "opposite_type_overlap",
           "near_without_overlap", "distant_without_overlap", "no_events")
BINS = ("2-5", "6-15", "16-30", "31-60", "61+")
COLORS = ("#738497", "#487cad", "#138579")


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify(path, expected):
    require(sha(path) == expected, "Checksum mismatch: "+str(path))


def load(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_json(path, obj):
    with Path(path).open("x") as f:
        json.dump(obj,f,indent=2,sort_keys=True,allow_nan=False)
        f.write("\n")


def overlap(a,b):
    return a["begin"] <= b["end"] and b["begin"] <= a["end"]


def gap(a,b):
    return max(0, a["begin"]-b["end"], b["begin"]-a["end"])


def match_pairs(pred,ref):
    """Same ordering and max-cardinality strategy as event_metrics, keep IDs.

    Return original list indices; equal coordinates preserve input order.
    Match assignment is descriptive and can be nonunique.
    """
    p = sorted(range(len(pred)),key=lambda i:(pred[i]["begin"],pred[i]["end"]))
    r = sorted(range(len(ref)),key=lambda i:(ref[i]["begin"],ref[i]["end"]))
    def disjoint(events,idx):
        return all(events[a]["end"] <= events[b]["begin"] for a,b in zip(idx,idx[1:]))
    if disjoint(pred,p) and disjoint(ref,r):
        i=j=0
        pairs=[]
        while i<len(p) and j<len(r):
            a,b=pred[p[i]],ref[r[j]]
            if a["end"] < b["begin"]:
                i+=1
            elif b["end"] < a["begin"]:
                j+=1
            else:
                pairs.append((p[i],r[j]))
                i+=1
                j+=1
        return pairs
    adj=[[j for j in range(len(r)) if overlap(pred[i],ref[r[j]])] for i in p]
    pm=[-1]*len(p)
    rm=[-1]*len(r)
    for source in range(len(p)):
        queue=deque([source])
        seen={source}
        parent={}
        free=-1
        while queue and free<0:
            node=queue.popleft()
            for other in adj[node]:
                if other in parent:
                    continue
                parent[other]=node
                matched=rm[other]
                if matched<0:
                    free=other
                    break
                if matched not in seen:
                    seen.add(matched)
                    queue.append(matched)
        if free>=0:
            other=free
            while other>=0:
                node=parent[other]
                previous=pm[node]
                pm[node]=other
                rm[other]=node
                other=previous
    return [(p[i],r[j]) for i,j in enumerate(pm) if j>=0]


def typed_pairs(p,r):
    pairs=[]
    for kind in KINDS:
        a=[i for i,e in enumerate(p) if e["type"]==kind]
        b=[i for i,e in enumerate(r) if e["type"]==kind]
        pairs.extend((a[i],b[j]) for i,j in match_pairs([p[i] for i in a],[r[j] for j in b]))
    return sorted(pairs)


def reason(event,other,near=5):
    """Geometry-only taxonomy; no interpretation of the underlying pixels."""
    if not other:
        return "no_events"
    hit=[e for e in other if overlap(event,e)]
    if any(e["type"]==event["type"] for e in hit):
        return "same_type_overlap_unmatched"
    if hit:
        return "opposite_type_overlap"
    if min(gap(event,e) for e in other)<=near:
        return "near_without_overlap"
    return "distant_without_overlap"


def duration_bin(event):
    n=event["end"]-event["begin"]
    require(n>=2,"Gradual duration required")
    return next(label for bound,label in zip((5,15,30,60,float("inf")),BINS) if n<=bound)


def validate_events(events,n,prediction):
    for e in events:
        a,b=e["begin"],e["end"]
        require(type(a) is int and type(b) is int and 0<=a<b<n
                and e["type"]==(HARD if b-a==1 else GRADUAL),"Invalid event")
    if prediction:
        require(all(a["end"]<=b["begin"] for a,b in zip(events,events[1:])),
                "Predicted intervals not sorted/disjoint")


def describe(values):
    if not values:
        return {"n":0,"median":None,"mean":None,"min":None,"max":None}
    return {"n":len(values),"median":statistics.median(values),"mean":statistics.mean(values),
            "min":min(values),"max":max(values)}


def iou(a,b):
    # Closed frame coordinates, including endpoint overlap.
    return max(0,min(a["end"],b["end"])-max(a["begin"],b["begin"])+1)/(max(a["end"],b["end"])-min(a["begin"],b["begin"])+1)


def inspect_inputs():
    verify(OFFICIAL,SHA)
    verify(BASE/"summary/summary.json",SHA)
    verify(FROZEN,FROZEN_SHA)
    s=load(OFFICIAL)
    require((s["status"],s["scope"],s["official_test_access"],s["videos"],s["frames"],
             s["reference_events"],s["invalid_reference_events"],s["excluded_videos"])==
            ("PASS","official_test",True,500,3241806,7204,5,[]),"Archived benchmark mismatch")
    cfg=load(FROZEN)
    require(cfg["protocol"]["matching"]=="maximum_cardinality_one_to_one_inclusive_overlap",
            "Matching protocol mismatch")
    # Verify original metric implementation, not a modified evaluator.
    for rel,expected in cfg["implementation_sha256"].items():
        verify(rel,expected)
    auth=BASE.parent/"official_test_authorization.json"
    verify(auth,s["authorization_sha256"])
    require(load(auth)["official_test_authorized"] is True,"Authorization missing")
    inventory=None
    all_rows={}
    artifact_hashes={str(OFFICIAL):SHA,str(FROZEN):FROZEN_SHA,str(auth):sha(auth)}
    for m in METHODS:
        run=s["runs"][m]
        p=BASE/m/"inventory.json"
        q=BASE/m/"predictions.jsonl"
        t=BASE/"summary"/(m+"_per_video.jsonl")
        for path,h in ((p,run["inventory_sha256"]),(q,run["predictions_sha256"]),
                       (t,s["per_video_sha256"][m])):
            verify(path,h)
            artifact_hashes[str(path)]=h
        inv=load(p)
        if inventory is None:
            inventory=inv
            require(len(inv)==len({v["id"] for v in inv})==500 and
                    len({v["filename"] for v in inv})==500 and
                    sum(v["frame_count"] for v in inv)==3241806 and
                    all(v["source_split"]=="test" for v in inv),"Inventory mismatch")
        require(inv==inventory,"Different official membership")
        raw, scored=rows(q),rows(t)
        require(len(raw)==len(scored)==len(inv),"Rows mismatch")
        for v,a,b in zip(inv,raw,scored):
            require((v["id"],v["filename"],v["frame_count"])==
                    (a["id"],a["filename"],a["frame_count"]) and
                    (v["id"],v["filename"])==(b["id"],b["filename"]) and
                    a["predictions"]==b["predictions"],"Prediction membership mismatch")
            validate_events(a["predictions"],v["frame_count"],True)
            validate_events(b["references"],v["frame_count"],False)
            require(type(b["invalid_references"]) is int and b["invalid_references"]>=0,
                    "Invalid reference count")
        all_rows[m]=scored
    require(all(a["references"]==b["references"] and a["invalid_references"]==b["invalid_references"]
                for m in METHODS[1:] for a,b in zip(all_rows["B01"],all_rows[m])),"Reference mismatch")
    return s,inventory,all_rows,artifact_hashes


def analyze(s,inv,all_rows,near=5):
    errors={m:{k:{"fp":Counter({x:0 for x in REASONS}),"fn":Counter({x:0 for x in REASONS})}
               for k in KINDS} for m in METHODS}
    totals={m:{k:[0,0,0] for k in KINDS} for m in METHODS}
    agn={m:[0,0,0] for m in METHODS}
    dur={m:{b:{"references":0,"matched":0} for b in BINS} for m in METHODS}
    offset={m:{k:{"signed_begin":[],"absolute_begin":[],"absolute_end":[],"iou":[]} for k in KINDS}
            for m in METHODS}
    paired={k:Counter({"both_detected":0,"M01_only":0,"B02_only":0,"neither":0}) for k in KINDS}
    video_rows=[]
    cases={}
    event_records=[]
    nref=Counter()
    for pos,v in enumerate(inv):
        ref=all_rows["B01"][pos]["references"]
        preds={m:all_rows[m][pos]["predictions"] for m in METHODS}
        pairs={m:typed_pairs(preds[m],ref) for m in METHODS}
        matched={m:{j for _,j in pairs[m]} for m in METHODS}
        nref.update(e["type"] for e in ref)
        rec={"id":v["id"],"filename":v["filename"],"frames":v["frame_count"],
             "references":len(ref),"invalid_references":all_rows["B01"][pos]["invalid_references"]}
        def add_case(label,event,anchor_type,idx):
            if label in cases:
                return
            # One deterministic first video/reference/event per category.
            a=max(0,event["begin"]-15);b=min(v["frame_count"]-1,event["end"]+15)
            def window(events):
                return [e for e in events if e["begin"]<=b and e["end"]>=a]
            cases[label]={"id":v["id"],"filename":v["filename"],"anchor":event,
                          "anchor_source":anchor_type,"anchor_index":idx,"window":[a,b],
                          "references":window(ref),"predictions":{m:window(preds[m]) for m in METHODS},
                          "reference_match_status":{m: idx in matched[m] for m in METHODS}
                          if anchor_type=="reference" else None}
        for j,e in enumerate(ref):
            b=j in matched["B02"];m=j in matched["M01"]
            label="both_detected" if b and m else "M01_only" if m else "B02_only" if b else "neither"
            paired[e["type"]][label]+=1
            if label in ("M01_only","B02_only"):
                add_case(label+"_"+e["type"],e,"reference",j)
        for m in METHODS:
            p=preds[m];pr=pairs[m]
            rp={j:i for i,j in pr};pp={i:j for i,j in pr}
            require(len(pp)==len(rp)==len(pr),"Pairing not one-to-one")
            official=typed_counts(p,ref)
            a=counts(p,ref)
            require(list(a)==all_rows[m][pos]["type_agnostic_counts"],"Agnostic archived count mismatch")
            for i,n in enumerate(a):
                agn[m][i]+=n
            for k in KINDS:
                tp=sum(p[i]["type"]==k for i,j in pr)
                fp=sum(e["type"]==k for e in p)-tp
                fn=sum(e["type"]==k for e in ref)-tp
                actual=(tp,fp,fn)
                require(actual==official[k] and list(actual)==all_rows[m][pos]["typed_counts"][k],
                        "Typed identity matching count mismatch: "+m+" "+v["id"])
                for i,n in enumerate(actual):
                    totals[m][k][i]+=n
                for field,n in zip(("tp","fp","fn"),actual):
                    rec[m+"_"+k+"_"+field]=n
            total=[sum(rec[m+"_"+k+"_"+field] for k in KINDS) for field in ("tp","fp","fn")]
            rec[m+"_typed_f1"]=metrics(*total)["f1"] if total[0]+total[1]+total[2]>0 else None
            rec[m+"_fp"]=total[1];rec[m+"_fn"]=total[2]
            for j,e in enumerate(ref):
                k=e["type"]
                if k==GRADUAL:
                    q=dur[m][duration_bin(e)]
                    q["references"]+=1
                    q["matched"]+=int(j in rp)
                if j not in rp:
                    category=reason(e,p,near)
                    errors[m][k]["fn"][category]+=1
                    event_records.append({"id":v["id"],"method":m,"status":"FN",
                                          "event_index":j,"event":e,"category":category})
                else:
                    pred=p[rp[j]]
                    values=offset[m][k]
                    values["signed_begin"].append(pred["begin"]-e["begin"])
                    values["absolute_begin"].append(abs(pred["begin"]-e["begin"]))
                    values["absolute_end"].append(abs(pred["end"]-e["end"]))
                    values["iou"].append(iou(pred,e))
            for i,e in enumerate(p):
                if i not in pp:
                    category=reason(e,ref,near)
                    errors[m][e["type"]]["fp"][category]+=1
                    event_records.append({"id":v["id"],"method":m,"status":"FP",
                                          "event_index":i,"event":e,"category":category})
                    if m=="M01" and category=="distant_without_overlap":
                        add_case("M01_distant_FP_"+e["type"],e,"M01_prediction",i)
        video_rows.append(rec)
    require(dict(nref)=={HARD:4903,GRADUAL:2301} and sum(v["invalid_references"] for v in video_rows)==5,
            "Reference count differs")
    for m in METHODS:
        for k in KINDS:
            expected=s["results"][m]["typed"][k]
            require(totals[m][k]==[expected[a] for a in ("tp","fp","fn")],"Aggregate typed counts mismatch")
            require(sum(errors[m][k]["fp"].values())==expected["fp"] and
                    sum(errors[m][k]["fn"].values())==expected["fn"],"Error taxonomy incomplete")
        expected=s["results"][m]["type_agnostic"]
        require(agn[m]==[expected[a] for a in ("tp","fp","fn")],"Aggregate agnostic counts mismatch")
        for b in BINS:
            x=dur[m][b]
            x["recall"]=x["matched"]/x["references"] if x["references"] else None
        require(sum(x["references"] for x in dur[m].values())==2301 and
                sum(x["matched"] for x in dur[m].values())==totals[m][GRADUAL][0],"Duration accounting mismatch")
    for k in KINDS:
        c=paired[k]
        require(sum(c.values())==nref[k] and c["both_detected"]+c["M01_only"]==totals["M01"][k][0]
                and c["both_detected"]+c["B02_only"]==totals["B02"][k][0],"Paired reference totals mismatch")
    # For videos with no references and no predictions, F1 is undefined rather than zero.
    comparable=[v for v in video_rows if v["M01_typed_f1"] is not None and v["B02_typed_f1"] is not None]
    for v in comparable:
        v["M01_minus_B02_f1"]=v["M01_typed_f1"]-v["B02_typed_f1"]
    comparable.sort(key=lambda v:(v["M01_minus_B02_f1"],v["id"]))
    wins={label:sum((v["M01_minus_B02_f1"]>1e-12 if label=="M01_higher" else
                     v["M01_minus_B02_f1"]<-1e-12 if label=="B02_higher" else
                     abs(v["M01_minus_B02_f1"])<=1e-12) for v in comparable)
          for label in ("M01_higher","B02_higher","tie")}
    per_video={m:{"typed_f1":describe([v[m+"_typed_f1"] for v in video_rows
                                     if v[m+"_typed_f1"] is not None]),
                  "undefined_f1":sum(v[m+"_typed_f1"] is None for v in video_rows),
                  "fp":describe([v[m+"_fp"] for v in video_rows]),
                  "fn":describe([v[m+"_fn"] for v in video_rows]),
                  "zero_reference_videos":sum(v["references"]==0 for v in video_rows),
                  "fp_on_zero_reference_videos":sum(v[m+"_fp"] for v in video_rows if not v["references"])}
               for m in METHODS}
    return {"status":"PASS","scope":"posthoc_official_test_diagnostics_only",
            "new_inference":False,"threshold_optimization":False,"videos":len(inv),
            "reference_events":dict(nref),"invalid_reference_events":5,
            "totals":totals,"errors":errors,"near_gap_frames":near,"duration":dur,
            "paired_reference_outcomes":paired,"video_comparison":{"comparable":len(comparable),
            "undefined_excluded":len(inv)-len(comparable),"outcomes":wins,
            "largest_M01_advantage":[v for v in sorted(comparable,key=lambda v:(-v["M01_minus_B02_f1"],v["id"])) if v["M01_minus_B02_f1"]>1e-12][:5],
            "largest_B02_advantage":[v for v in comparable if v["M01_minus_B02_f1"]<-1e-12][:5]},
            "video_distributions":per_video,
            "matched_localization":{m:{k:{a:describe(x) for a,x in offset[m][k].items()} for k in KINDS} for m in METHODS},
            "cases":cases,"limitations":[
                "Pair identities may not be unique under the fixed maximum-cardinality overlap protocol.",
                "Geometrical error categories are mutually exclusive diagnostic proxies, not visual or causal labels.",
                "Near-gap definition is descriptive and does not change benchmark correctness.",
                "Duration is end minus begin in decoded-frame coordinates, not seconds.",
                "All results reuse official-test observations; no inference, model selection or tuning.",
                "Case timelines are selected illustrations, not estimates of prevalence."
            ]},video_rows,event_records


def make_charts(summary,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"font.size":11})
    def finish(fig,name,foot):
        fig.text(.5,.015,foot,ha="center",fontsize=9,color="#475569")
        fig.tight_layout(rect=(0,.06,1,.95))
        fig.savefig(out/name,dpi=160,bbox_inches="tight")
        plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(11,4.7))
    fig.suptitle("Official-test error counts by transition type",fontweight="bold",fontsize=16)
    for a,k in zip(ax,KINDS):
        x=np.arange(3)
        fp=[summary["totals"][m][k][1] for m in METHODS]
        fn=[summary["totals"][m][k][2] for m in METHODS]
        a.bar(x-.18,fp,.36,label="False positives",color="#df9460")
        a.bar(x+.18,fn,.36,label="False negatives",color="#597ab0")
        a.set_xticks(x,METHODS);a.set_title(k.replace("_"," ").title())
        a.set_ylabel("Events");a.grid(axis="y",alpha=.2);a.set_axisbelow(True)
        a.legend()
    finish(fig,"errors_by_type.png","500 official test videos; fixed typed one-to-one overlap matching.")
    fig,ax=plt.subplots(figsize=(9,4.8))
    x=np.arange(len(BINS))
    for j,m in enumerate(METHODS):
        vals=[100*summary["duration"][m][b]["recall"] if summary["duration"][m][b]["recall"] is not None else np.nan for b in BINS]
        ax.bar(x+(j-1)*.25,vals,.24,label=m,color=COLORS[j])
    ax.set_xticks(x,[b+"\n(n="+str(summary["duration"]["M01"][b]["references"])+")" for b in BINS])
    ax.set_xlabel("Reference duration (end - begin, frames)")
    ax.set_ylabel("Matched gradual references (%)");ax.set_ylim(0,105)
    ax.set_title("Gradual-transition recall by reference duration",fontweight="bold")
    ax.grid(axis="y",alpha=.2);ax.set_axisbelow(True);ax.legend()
    finish(fig,"gradual_duration_recall.png","Reference-conditioned recall only; no duration-conditioned precision or threshold changes.")
    fig,ax=plt.subplots(figsize=(9,4.5))
    labels=["Both","M01 only","B02 only","Neither"]
    keys=["both_detected","M01_only","B02_only","neither"]
    colors=["#7899ae","#138579","#d28c55","#aab0b9"]
    for i,k in enumerate(KINDS):
        left=0
        for label,key,color in zip(labels,keys,colors):
            n=summary["paired_reference_outcomes"][k][key]
            ax.barh(i,n,left=left,color=color,label=label if i==0 else None)
            if n>100:
                ax.text(left+n/2,i,str(n),ha="center",va="center",fontsize=10)
            left+=n
    ax.set_yticks([0,1],["Hard cut","Gradual"]);ax.invert_yaxis()
    ax.set_xlabel("Reference events");ax.set_title("Paired reference detection: M01 vs B02",fontweight="bold")
    ax.legend(ncol=4,loc="lower center",bbox_to_anchor=(.5,-.35))
    fig.subplots_adjust(bottom=.25)
    finish(fig,"paired_reference_outcomes.png","A fixed deterministic pairing is used; equally valid maximum matchings may change individual identities.")
    cases=summary["cases"]
    if cases:
        fig,axs=plt.subplots(len(cases),1,figsize=(10,2.1*len(cases)),squeeze=False)
        for a,(label,c) in zip(axs[:,0],cases.items()):
            lo,hi=c["window"]
            a.axvspan(c["anchor"]["begin"],c["anchor"]["end"],alpha=.14,color="black")
            for y,(name,events) in enumerate([("Reference",c["references"])]+list(c["predictions"].items())):
                for e in events:
                    a.plot([max(lo,e["begin"]),min(hi,e["end"])],[y]*2,lw=5,
                           color="#3868a7" if e["type"]==HARD else "#d07f41",solid_capstyle="butt")
            a.set_xlim(lo,hi);a.set_yticks(range(4),["Ref","B01","B02","M01"]);a.invert_yaxis()
            a.set_title(label.replace("_"," ")+" | "+c["id"],loc="left",fontsize=10)
            a.set_xlabel("Decoded frame index")
        finish(fig,"case_timelines.png","Blue: hard cut. Orange: gradual. Shaded: anchor. Geometry illustrations only; no visual cause asserted.")


def main():
    head=subprocess.check_output(["git","rev-parse","HEAD"],universal_newlines=True).strip()
    require(head==HEAD,"Unexpected project checkpoint")
    require(not OUT.exists(),"Output already exists; preserve evidence before retry")
    require(not subprocess.check_output(["git","status","--porcelain","--untracked-files=no"]).strip(),"Tracked changes present")
    proto=load(PROTOCOL)
    require(proto["scope"]=="posthoc_official_test_diagnostics_only" and proto["near_gap_frames"]==5
            and proto["source_summary_sha256"]==SHA and not proto["new_inference"]
            and not proto["threshold_optimization"],"Unexpected diagnostic protocol")
    s,inv,data,hashes=inspect_inputs()
    print("PASS: verified all three prediction archives and common official inventory",flush=True)
    summary,videos,events=analyze(s,inv,data,proto["near_gap_frames"])
    print("PASS: reproduced all archived per-video and aggregate counts",flush=True)
    # Write only new diagnostics, never the existing benchmark.
    OUT.mkdir(parents=True,exist_ok=False)
    with (OUT/"per_video.csv").open("x",newline="") as f:
        fields=list(videos[0])
        if "M01_minus_B02_f1" not in fields:
            fields.append("M01_minus_B02_f1")
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader();writer.writerows(videos)
    with (OUT/"unmatched_events.jsonl").open("x") as f:
        for e in events:
            f.write(json.dumps(e,sort_keys=True,allow_nan=False)+"\n")
    make_charts(summary,OUT)
    summary["source_sha256"]=hashes
    summary["protocol_sha256"]=sha(PROTOCOL)
    summary["runner_sha256"]=sha(Path(__file__))
    summary["starting_checkpoint"]=head
    summary["artifacts_sha256"]={p.name:sha(p) for p in sorted(OUT.iterdir())}
    write_json(OUT/"summary.json",summary)
    print("========== ERROR ANALYSIS SUMMARY ==========")
    for m in METHODS:
        print(m,json.dumps(summary["totals"][m],sort_keys=True))
    print("PAIRED:",json.dumps(summary["paired_reference_outcomes"],sort_keys=True))
    print("VIDEO COMPARISON:",summary["video_comparison"]["outcomes"])
    print("GRADUAL DURATION:",json.dumps(summary["duration"],sort_keys=True))
    print("M01 ERROR TAXONOMY:",json.dumps(summary["errors"]["M01"],sort_keys=True))
    print("CASES:",len(summary["cases"]))
    print("SAVED:",OUT/"summary.json","SHA256:",sha(OUT/"summary.json"))
    print("PASS: Phase 16 diagnostic analysis; no new inference or threshold optimization")


if __name__=="__main__":
    main()
