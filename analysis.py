"""Reproduce the tables and sensitivity analysis. All times are in seconds."""
from pathlib import Path
import csv
import json
from collections import defaultdict
import numpy as np

root=Path(__file__).resolve().parent

def read(name):
    with (root/name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def write(name,header,rows):
    with (root/name).open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f)
        w.writerow(header.split())
        w.writerows(rows)

def vector(records,key):
    return np.array([int(r[key]) for r in records],dtype=float)

def green(n):
    """Split 60 s of usable green, with 10 s minimum. One value per unordered pair."""
    i,j=np.triu_indices(len(n),1)
    a,b=n[i],n[j]
    out=np.full(len(a),30.)
    np.divide(60*a,a+b,out=out,where=a+b>0)
    return np.clip(out,10,50)

def sequence(target,step):
    previous=np.full_like(target,30.)
    for k in range(8):
        current=target if k<4 else 60-target
        previous=previous+np.clip(current-previous,-step,step)
        yield previous

def main():
    rows=read("counts.csv")
    ref=vector(rows,"ref")
    target=green(ref)
    low,high=vector(rows,"p10"),vector(rows,"p25")
    mix=(low+high)/2
    mean=lambda v:float(np.mean(v))
    def metrics(g):
        e=abs(g-target)
        return [mean(e),float(np.quantile(e,.90)),100*mean(e>5+1e-10)]
    rules={f"p{t}":vector(rows,f"p{t}") for t in range(10,76)}
    cases={"p10":low,"p25":high,"p50":rules["p50"],"p75":rules["p75"],"mix":mix}
    write("main.csv","rule mae_count mae_s q90_s over5_pct",
          [["equal","",*metrics(30)]]+[[k,mean(abs(n-ref)),*metrics(green(n))] for k,n in cases.items()])
    errors={k:abs(green(n)-target) for k,n in cases.items()}
    reg=[]
    for name,sel in [("equal",target==30),("bound",abs(target-30)==20),
                     ("inside",(target!=30)&(abs(target-30)<20))]:
        reg.append([name,sum(sel),*[mean(errors[k][sel]) for k in ("p25","mix")]])
    write("regimes.csv","group pairs p25 mix",reg)
    i,j=np.triu_indices(len(ref),1)
    delta=errors["mix"]-errors["p25"]
    loo=[[k,mean(delta[(i!=k)&(j!=k)])] for k in range(len(ref))]
    write("leave_one_out.csv","omitted_index delta_seconds",loo)
    train=np.array([r["split"]=="train" for r in rows])
    def splits(n):
        return [mean(abs(green(n[m])-green(ref[m]))) for m in
                (train,~train,np.ones(len(ref),dtype=bool))]
    scan=[[int(name[1:])/100,*splits(n)] for name,n in rules.items()]
    write("scan.csv","threshold train test all",scan)
    weights=[]
    for w in np.linspace(0,1,101):
        n=high+w*(low-high)
        weights.append([w,*splits(n),*[mean(abs(green(n[m])-green(ref[m]))) for m in
                                     (slice(0,70),slice(70,140))]])
    write("weights.csv","weight train test all first70 last70",weights)
    for group,data in [("threshold",scan),("weight",weights)]:
        print(group,"min_train",min(data,key=lambda a:a[1])[:4],"min_all",min(data,key=lambda a:a[3])[:4])
    duplicate=defaultdict(list)
    for r in read("images.csv"):
        duplicate[r["sha256"]].append(int(r["index"]))
    repeated=[index for ids in duplicate.values() if len(ids)>1 for index in ids]
    subsets=[]
    for name,sel in [("no_tuktuk",vector(rows,"tuk")==0),
                     ("no_duplicates",~np.isin(np.arange(len(rows)),repeated))]:
        subsets.append([name,sum(sel),len(green(ref[sel])),
                        *[mean(abs(green(n[sel])-green(ref[sel]))) for n in (high,mix,rules["p15"])]])
    write("subsets.csv","subset images pairs p25 mix p15",subsets)
    near=read("near.csv")
    near_ref=vector(near,"ref")
    a,b=vector(near,"p10"),vector(near,"p25")
    close=[[name,mean(abs(n-near_ref)),mean(abs(green(n)-green(near_ref)))]
           for name,n in [("p10",a),("p25",b),("mix",(a+b)/2)]]
    write("zone.csv","rule mae_count mae_s",close)
    print("zone",len(near),sum(near_ref),close)
    dynamic=[]
    for step in (40,10,5):
        row=[step]
        for n in [ref,high,rules["p14"],mix]:
            row.append(mean([mean(abs(x-y)) for x,y in zip(sequence(green(n),step),sequence(target,40))]))
        dynamic.append(row)
    write("cycles.csv","step reference p25 p14 mix",dynamic)
    print("cycles",dynamic)
    print("main",metrics(green(high)),metrics(green(mix)))
    print("reference",sum(ref),"duplicate",repeated,"wins",sum(delta<-1e-8))
    print("regimes",reg,"subsets",subsets)

if __name__=="__main__":
    main()

