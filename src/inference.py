import io
import zipfile
from pathlib import Path
import cv2
import torch
import numpy as np
from .model import AutoInspect

ROOT=Path(__file__).resolve().parents[1]
torch.set_num_threads(min(4,torch.get_num_threads()))
def load_model(key):
    net=AutoInspect(auxiliary=key=='F')
    name=f'{key}_best.pth'
    if (ROOT/name).exists():
        src=ROOT/name
    else:
        with zipfile.ZipFile(ROOT/'AutoInspect_Advanced.zip') as z:
            src=io.BytesIO(z.read(name))
    net.load_state_dict(torch.load(src,map_location='cpu',weights_only=True))
    net.size = 256 if key=='D' else 512
    return net.eval()

@torch.inference_mode()
def predict(net,image):
    rgb=cv2.resize(image,(net.size,net.size),interpolation=cv2.INTER_AREA)
    x=torch.tensor(rgb).float()/255
    x=(x-torch.tensor([.485,.456,.406]))/torch.tensor([.229,.224,.225])
    z,_=net(x.permute(2,0,1).unsqueeze(0))
    if net.size==512: z=torch.nn.functional.interpolate(z,size=(256,256),mode='bilinear',align_corners=False)
    return z[0,0].sigmoid().numpy()

def overlay(image,mask):
    region=cv2.resize(mask.astype('uint8'),image.shape[1::-1],interpolation=cv2.INTER_NEAREST)
    output=image.copy()
    hit=region>0
    output[hit]=image[hit]*.52+np.array([255,98,52])*.48
    contours=cv2.findContours(region,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]
    cv2.drawContours(output,contours,-1,(255,241,151),max(1,max(image.shape)//450))
    return output,region*255
