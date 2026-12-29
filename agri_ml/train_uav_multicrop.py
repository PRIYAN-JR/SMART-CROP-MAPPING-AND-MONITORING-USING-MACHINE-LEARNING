from __future__ import annotations
import json, random
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from agri_ml.model import CropCNNLSTM

ROOT=Path(__file__).resolve().parents[1]
CLASSES=["Pulses","Rice","Soybean"]
OUT_MANIFEST=ROOT/"data"/"uav_rice_pulses_soybean_manifest.csv"
MODEL_PATH=ROOT/"models"/"uav_rice_pulses_soybean_cnn_lstm.pt"
REPORT_PATH=ROOT/"outputs"/"uav_rice_pulses_soybean_evaluation.json"
MEAN=(0.485,0.456,0.406); STD=(0.229,0.224,0.225)

def make_frame(seed):
    main=pd.read_csv(ROOT/"data"/"manifest.csv",keep_default_na=False)
    main=main[main.label.isin(["Pulses","Rice"])].copy()
    soy=pd.read_csv(ROOT/"data"/"soybean_uav_manifest.csv",keep_default_na=False)
    frame=pd.concat([main,soy],ignore_index=True,sort=False)
    frame=frame[frame.image_path.map(lambda p:(ROOT/str(p)).is_file())].copy()
    frame["field_group_id"]=frame.field_group_id.fillna("").astype(str)
    frame["observed_at"]=frame.observed_at.fillna("").astype(str)
    # One image per plot per date makes a real chronological series without same-day replicate views.
    frame=frame.sort_values(["field_group_id","observed_at","source_image_id"])
    usable=frame.field_group_id.ne("") & frame.observed_at.ne("")
    frame=pd.concat([frame[usable].drop_duplicates(["field_group_id","observed_at"]),frame[~usable]])
    frame["sequence_id"]=np.where(frame.field_group_id.ne(""),frame.field_group_id,frame.source_image_id.astype(str))
    frame["split"]=""
    rng=np.random.default_rng(seed)
    for label, rows in frame.groupby("label"):
        groups=np.array(sorted(rows.sequence_id.unique())); rng.shuffle(groups)
        n=len(groups); ntr=max(1,int(round(.70*n))); nv=max(1,int(round(.15*n))) if n>=7 else 0
        assignments={g:"train" for g in groups[:ntr]}
        assignments.update({g:"val" for g in groups[ntr:ntr+nv]})
        assignments.update({g:"test" for g in groups[ntr+nv:]})
        frame.loc[rows.index,"split"]=[assignments[g] for g in rows.sequence_id]
    return frame.sort_values(["label","sequence_id","observed_at"]).reset_index(drop=True)

class Sequences(Dataset):
    def __init__(self, frame, split, features):
        self.items=[]; self.features=features
        for seq, rows in frame[frame.split.eq(split)].groupby("sequence_id",sort=True):
            rows=rows.sort_values("observed_at")
            self.items.append((str(seq),[str(p) for p in rows.image_path],CLASSES.index(str(rows.iloc[0].label))))
    def __len__(self): return len(self.items)
    def __getitem__(self,i):
        seq,paths,label=self.items[i]
        return [self.features[p] for p in paths],label,seq

def collate(batch):
    lengths=torch.tensor([len(x[0]) for x in batch],dtype=torch.long)
    tensor=torch.zeros(len(batch),int(lengths.max()),512)
    for i,(seq,_,_) in enumerate(batch): tensor[i,:len(seq)]=torch.stack(seq)
    return tensor,lengths,torch.tensor([x[1] for x in batch]),[x[2] for x in batch]

def evaluate(model, loader, device):
    model.eval(); y=[]; pred=[]; ids=[]
    with torch.no_grad():
        for images,lengths,labels,seqs in loader:
            logits=model(images.to(device),lengths,encoded=True)
            y+=labels.tolist(); pred+=logits.argmax(1).cpu().tolist(); ids+=seqs
    return y,pred,ids

def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--epochs",type=int,default=8); parser.add_argument("--batch-size",type=int,default=8); parser.add_argument("--seed",type=int,default=42)
    args=parser.parse_args(); random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    frame=make_frame(args.seed); OUT_MANIFEST.parent.mkdir(parents=True,exist_ok=True); frame.to_csv(OUT_MANIFEST,index=False)
    demo_path=ROOT/"models"/"kaggle_crop_demo_cnn_lstm.pt"
    model=CropCNNLSTM(len(CLASSES),pretrained=False)
    if demo_path.is_file():
        ckpt=torch.load(demo_path,map_location="cpu",weights_only=True)
        state={k.removeprefix("cnn."):v for k,v in ckpt["state_dict"].items() if k.startswith("cnn.")}
        model.cnn.load_state_dict(state)
    for p in model.cnn.parameters(): p.requires_grad=False
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu"); model.to(device); model.eval(); model.cnn.eval()
    transform=transforms.Compose([transforms.Resize(256),transforms.CenterCrop(224),transforms.ToTensor(),transforms.Normalize(MEAN,STD)])
    paths=frame.image_path.drop_duplicates().tolist(); features={}
    print(f"Encoding {len(paths):,} UAV images on {device}",flush=True)
    with torch.no_grad():
        for start in range(0,len(paths),16):
            batch=[]
            for rel in paths[start:start+16]:
                with Image.open(ROOT/str(rel)) as im: batch.append(transform(im.convert("RGB")))
            encoded=model.cnn(torch.stack(batch).to(device)).cpu()
            features.update({str(path):encoded[i] for i,path in enumerate(paths[start:start+16])})
            if start%512<16 or start+16>=len(paths): print(f"Encoded {min(start+16,len(paths)):,}/{len(paths):,}",flush=True)
    ds={s:Sequences(frame,s,features) for s in ("train","val","test")}
    loaders={s:DataLoader(ds[s],batch_size=args.batch_size,shuffle=s=="train",num_workers=0,collate_fn=collate) for s in ds}
    optimizer=torch.optim.AdamW(list(model.lstm.parameters())+list(model.classifier.parameters()),lr=1e-3)
    loss_fn=nn.CrossEntropyLoss(); best=-1; history=[]; MODEL_PATH.parent.mkdir(exist_ok=True)
    for epoch in range(1,args.epochs+1):
        model.train(); model.cnn.eval(); total=correct=count=0
        for images,lengths,labels,_ in loaders["train"]:
            images,labels=images.to(device),labels.to(device); optimizer.zero_grad(set_to_none=True)
            logits=model(images,lengths,encoded=True); loss=loss_fn(logits,labels); loss.backward(); optimizer.step()
            total+=loss.item()*len(labels); correct+=(logits.argmax(1)==labels).sum().item(); count+=len(labels)
        vy,vp,_=evaluate(model,loaders["val"],device); vacc=accuracy_score(vy,vp)
        history.append({"epoch":epoch,"train_loss":total/max(count,1),"train_accuracy":correct/max(count,1),"validation_accuracy":vacc})
        print(f"Epoch {epoch}/{args.epochs} train={correct/max(count,1):.1%} val={vacc:.1%}",flush=True)
        if vacc>best:
            best=vacc; torch.save({"state_dict":model.state_dict(),"classes":CLASSES,"sequence_mode":"true repeated Common Bean and HTP-Soy plot-date observations; Rice single-frame","model_name":"UAV Rice/Pulses/Soybean CNN-LSTM","uav_verified":True},MODEL_PATH)
    checkpoint=torch.load(MODEL_PATH,map_location=device,weights_only=True); model.load_state_dict(checkpoint["state_dict"])
    y,p,ids=evaluate(model,loaders["test"],device)
    report={k:v for k,v in classification_report(y,p,labels=list(range(len(CLASSES))),target_names=CLASSES,output_dict=True,zero_division=0).items()}
    result={"model":"UAV Rice/Pulses/Soybean CNN-LSTM","classes":CLASSES,"test_accuracy":accuracy_score(y,p),"test_sequences":len(y),"evaluation_status":"source-confounded development split; not a generalization estimate","evaluation_method":"plot-grouped train/validation/test for Pulses and Soybean; Rice split by individual source images because field IDs are unavailable","source_confounding":"Each crop class is represented by a different source dataset/camera/domain, so class scores can reflect source appearance rather than crop identity.","confusion_matrix":confusion_matrix(y,p,labels=list(range(len(CLASSES)))).tolist(),"classification_report":report,"history":history,"split_sequence_counts":{s:len(v) for s,v in ds.items()},"temporal_sequences":{"Pulses":int(frame[(frame.label=="Pulses")&(frame.split=="test")].sequence_id.nunique()),"Soybean":int(frame[(frame.label=="Soybean")&(frame.split=="test")].sequence_id.nunique()),"Rice":0},"limitations":["Rice, Common Bean (mapped to Pulses), and Soybean are from separate datasets; this small study cannot establish cross-field generalization.","Rice has no field IDs and uses single-frame, image-level splits.","Common Bean and HTP-Soy plot groups are disjoint between splits; soybean has three actual dates per plot.","The 7-class photo demo has mixed viewpoint; it is not a UAV-only predictor."],"test_sequence_ids":ids}
    REPORT_PATH.parent.mkdir(exist_ok=True); REPORT_PATH.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(f"Test accuracy {result['test_accuracy']:.1%} ({len(y)} sequences); model {MODEL_PATH}",flush=True)
if __name__=="__main__": main()
