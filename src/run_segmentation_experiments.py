import argparse,csv,time,uuid,json
from pathlib import Path
from datetime import datetime,timezone
import cv2,numpy as np,pandas as pd
cv2.setNumThreads(1)
from segmentation import global_threshold_numpy,otsu_numpy,adaptive_mean_numpy,edge_mask

def iou_ignore(pred,gt):
    pred=np.asarray(pred)>0; gt=np.asarray(gt)
    if pred.shape!=gt.shape: raise ValueError("shape mismatch")
    valid=gt!=127; truth=gt==255
    inter=np.logical_and(pred,truth)[valid].sum(); union=np.logical_or(pred,truth)[valid].sum()
    return 1.0 if union==0 else float(inter/union)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--csv",default="split.csv");p.add_argument("--root",default=".")
    p.add_argument("--subset",choices=["train","val","development","test"],default="development")
    p.add_argument("--method",choices=["global","otsu","otsu_opening","adaptive","sobel","prewitt","roberts","laplacian","log","canny"],default="otsu")
    p.add_argument("--threshold",type=int,default=127);p.add_argument("--polarity",choices=["bright","dark"],default="bright")
    p.add_argument("--block-size",type=int,default=31);p.add_argument("--C",type=float,default=5)
    p.add_argument("--percentile",type=float,default=85);p.add_argument("--author",default="Segmentation Engineer")
    p.add_argument("--output",default="experiments/segmentation_runs.csv")
    p.add_argument("--save-masks",default="",help="optional folder to save binary prediction masks as 0/255 PNG")
    args=p.parse_args();df=pd.read_csv(args.csv)
    required={"image","label","split","class"}
    if not required.issubset(df.columns): raise ValueError(f"CSV needs {required}; got {list(df.columns)}")
    selected=df[df.split.isin(["train","val"])] if args.subset=="development" else df[df.split==args.subset]
    if selected.empty: raise ValueError("No selected rows")
    rows=[];root=Path(args.root)
    mask_dir=Path(args.save_masks) if args.save_masks else None
    if mask_dir: mask_dir.mkdir(parents=True,exist_ok=True)
    for _,r in selected.iterrows():
        ip=root/str(r.image);mp=root/str(r.label)
        bgr=cv2.imread(str(ip));gt=cv2.imread(str(mp),cv2.IMREAD_GRAYSCALE)
        if bgr is None: raise FileNotFoundError(ip)
        if gt is None: raise FileNotFoundError(mp)
        gray=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
        if gray.shape!=gt.shape: raise ValueError(f"Image/mask size mismatch: {ip}")
        start=time.perf_counter()
        if args.method=="global": pred=global_threshold_numpy(gray,args.threshold,args.polarity)
        elif args.method=="otsu": _,pred=otsu_numpy(gray,args.polarity)
        elif args.method=="otsu_opening":
            _,pred=otsu_numpy(gray,args.polarity)
            pred=cv2.morphologyEx(pred,cv2.MORPH_OPEN,np.ones((3,3),np.uint8),iterations=1)
        elif args.method=="adaptive": pred=adaptive_mean_numpy(gray,args.block_size,args.C,args.polarity)
        else: pred=edge_mask(gray,args.method,args.percentile)
        elapsed=time.perf_counter()-start
        rows.append({"run_id":uuid.uuid4().hex[:8],"date":datetime.now(timezone.utc).isoformat(),
        "author":args.author,"pipeline":"raw_grayscale","stage":"segmentation","method":args.method,
        "parameters":json.dumps(vars(args)),"seed":"","time_s":elapsed,"metric_name":"IoU_ignore_127",
        "metric_value":iou_ignore(pred,gt),"image":r.image,"class":r["class"],"split":r.split})
    out=pd.DataFrame(rows);Path(args.output).parent.mkdir(parents=True,exist_ok=True);out.to_csv(args.output,index=False)
    print(f"n={len(out)} mean IoU={out.metric_value.mean():.6f} std={out.metric_value.std(ddof=1):.6f}; saved {args.output}")
if __name__=="__main__":main()
