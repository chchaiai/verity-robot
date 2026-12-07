"""Train a three-state square reader on the owner's previously grouped training captures."""
import json,sys,random,time
from pathlib import Path
import cv2,numpy as np,torch
from torch import nn
HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]
sys.path.insert(0,str(BASE/"runs/board90-disc-399ec57e"))
from paths import BASE as OLD
from board import read_image
from fit import inputs,fit_geometry,objects,HOME
from disc import patch_set
from train_piece import augment

class Colour(nn.Module):
    def __init__(self):
        super().__init__()
        layers=[]
        for a,b in ((5,24),(24,32),(32,48)):
            layers.extend((nn.Conv2d(a,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.ReLU(),nn.MaxPool2d(2)))
        self.features=nn.Sequential(*layers)
        self.classify=nn.Sequential(nn.Flatten(),nn.Linear(48*6*6,64),nn.ReLU(),nn.Dropout(.18),nn.Linear(64,3))
    def forward(self,x):
        gray=x.mean(1,keepdim=True)
        lum=(gray-gray.mean((2,3),keepdim=True))/(gray.std((2,3),keepdim=True,unbiased=False)+.045)
        ink=(x[:,0:1]-x[:,1:2])/(gray+.14)
        return self.classify(self.features(torch.cat((x,lum.clamp(-4,4),ink.clamp(-1,1)*3),1)))

def main():
    torch.manual_seed(37);np.random.seed(37);random.seed(37)
    cv2.setNumThreads(2);torch.set_num_threads(3);torch.backends.cudnn.deterministic=True
    rows,split=inputs();chips=[];kinds=[]
    def add(p,k):
        chips.append(cv2.resize(p,(48,48),interpolation=cv2.INTER_AREA)[:,:,::-1].copy())
        kinds.append(0 if k==0 else 1 if k>=8 else 2)
    for i in split["train"]:
        row=rows[i];im=read_image(row["path"]);h=fit_geometry(row)
        if h is not None:
            for patch,k in zip(patch_set(im,h),HOME):add(patch,k)
        else:
            c,xy,sizes=objects(row)
            for k,point,wh in zip(c,xy,sizes):
                if min(wh)>=9:add(cv2.getRectSubPix(im,tuple(np.rint(wh*1.72).astype(int)),tuple(map(float,point))),k)
    x=torch.tensor(np.array(chips),device="cuda").permute(0,3,1,2)
    y=torch.tensor(kinds,device="cuda");model=Colour().cuda().to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW(model.parameters(),lr=.0011,weight_decay=.001);epochs=19
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00006)
    stats=[];start=time.monotonic()
    for ep in range(epochs):
        hits=0
        for ids in torch.randperm(len(y),device="cuda").split(128):
            z=augment(x[ids].float()/255)
            score=model(z.contiguous(memory_format=torch.channels_last))
            loss=nn.functional.cross_entropy(score,y[ids],label_smoothing=.012)
            opt.zero_grad(set_to_none=True);loss.backward();opt.step();hits+=(score.argmax(1)==y[ids]).sum().item()
        sch.step();stats.append(hits/len(y));print(ep+1,stats[-1],flush=True)
    model.cpu().eval();torch.save(model.state_dict(),HERE/"colour.pt")
    wrapped=nn.Sequential(model,nn.Softmax(1)).eval()
    example=x[:90].float().cpu().contiguous()/255
    torch.onnx.export(wrapped,example,str(HERE/"colour.onnx"),input_names=["squares"],output_names=["state"],opset_version=12,dynamo=False)
    import onnxruntime as ort
    out=ort.InferenceSession(str(HERE/"colour.onnx"),providers=["CPUExecutionProvider"]).run(None,{"squares":example.numpy()})[0]
    with torch.no_grad():delta=float(np.abs(out-wrapped(example).numpy()).max())
    assert delta<.0001
    (HERE/"training.json").write_text(json.dumps(dict(train_ids=split["train"],class_counts=np.bincount(kinds).tolist(),class_order=["empty","red","black"],seed=37,curve=stats,seconds=time.monotonic()-start,onnx_error=delta),indent=2),encoding="utf8")
if __name__=="__main__":main()

