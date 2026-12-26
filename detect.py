"""Build all counts and the four photographic illustrations from the public dataset."""
import argparse
import csv
import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path
import hashlib
os.environ.setdefault("YOLO_OFFLINE","true")
os.environ.setdefault("YOLO_CONFIG_DIR",str(Path("config").resolve()))
import cv2
import torch
from ultralytics import YOLO

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,default=Path("traffic/Non-Split"))
    parser.add_argument("--weights",type=Path,default=Path("yolo11s.pt"))
    parser.add_argument("--out",type=Path,default=Path("."))
    opt=parser.parse_args()
    opt.out.mkdir(parents=True,exist_ok=True)
    paths=sorted(opt.data.glob("*.jpg"))
    if len(paths)!=140:
        raise ValueError("Expected 140 JPEG files from the Non-Split folder")
    if not opt.weights.is_file():
        raise FileNotFoundError(opt.weights)
    torch.set_num_threads(4)
    model=YOLO(str(opt.weights))
    points=json.loads(Path(__file__).with_name("points.json").read_text())
    near=[]
    rows=[]
    hashes=[]
    for j,p in enumerate(paths):
        xml=ET.parse(p.with_suffix(".xml"))
        names=[o.text.lower() for o in xml.findall("object/name")]
        ref=sum(t in {"car","motorcycle","bus","truck"} for t in names)
        img=cv2.imread(str(p))
        h,w=img.shape[:2]
        result=model.predict(img,conf=0.10,iou=0.70,imgsz=640,
                             classes=[2,3,5,7],device="cpu",verbose=False)[0]
        conf=result.boxes.conf.numpy()
        counts=[int(sum(conf>=i/100)) for i in range(10,76)]
        rows.append([p.name,ref,*[counts[i-10] for i in (10,25,50,75)],
                     names.count("tuktuk"),xml.findtext("folder"),*counts])
        hashes.append([j,p.name,hashlib.sha256(p.read_bytes()).hexdigest()])
        if j in (0,30):
            if j==30:
                cv2.imwrite(str(opt.out/"raw30.jpg"),img)
            pic=result[conf>=.25].plot(line_width=3,conf=False,labels=False)
            cv2.imwrite(str(opt.out/f"det{j}.jpg"),pic)
        if p.name in points:
            scores=[s for (x,y,_,_),s in zip(result.boxes.xywhn.tolist(),conf.tolist())
                    if y>=.60 and .05<=x<=.92]
            near.append([p.name,len(points[p.name]),len(scores),sum(s>=.25 for s in scores)])
            if j==13:
                cv2.rectangle(img,(int(w*.05),int(h*.60)),(int(w*.92),h-1),(0,225,255),3)
                for x,y in points[p.name]:
                    cv2.circle(img,(round(x*w/336),round(y*h/231)),7,(0,255,50),-1)
                cv2.imwrite(str(opt.out/"near.jpg"),img)
        if j%20==0:
            print(j,flush=True)
    for filename,columns,values in [
        ("counts.csv",["file","ref","t10","t25","t50","t75","tuk","split"]+
         [f"p{t}" for t in range(10,76)],rows),
        ("near.csv",["file","ref","p10","p25"],near),
        ("images.csv",["index","file","sha256"],hashes)]:
        with (opt.out/filename).open("w",newline="",encoding="utf8") as file:
            writer=csv.writer(file)
            writer.writerow(columns)
            writer.writerows(values)
if __name__=="__main__":
    main()
