import torch

import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet34, ResNet34_Weights

def conv(a,b):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=1,bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True))

class AutoInspect(nn.Module):
    def __init__(self, auxiliary=False, pretrained=False):
        super().__init__()
        r = resnet34(weights=ResNet34_Weights.DEFAULT if pretrained else None)
        self.stem = nn.Sequential(r.conv1,r.bn1,r.relu)
        self.enc = nn.ModuleList([nn.Sequential(r.maxpool,r.layer1),r.layer2,r.layer3,r.layer4])
        self.dec = nn.ModuleList([nn.Sequential(conv(a,b),conv(b,b))
                                  for a,b in [(768,128),(256,96),(160,64),(128,32)]])
        self.refine = conv(32,16)
        self.mask = nn.Conv2d(16,1,1)
        self.edge = nn.Conv2d(16,1,1) if auxiliary else None

    def forward(self,x):
        feats = [self.stem(x)]
        for layer in self.enc:
            feats.append(layer(feats[-1]))
        z = feats.pop()
        for block,skip in zip(self.dec,reversed(feats)):
            z = F.interpolate(z,size=skip.shape[-2:],mode='bilinear',align_corners=False)
            z = block(torch.cat([z,skip],dim=1))
        z = self.refine(F.interpolate(z,size=x.shape[-2:],mode='bilinear',align_corners=False))
        return self.mask(z), self.edge(z) if self.edge is not None else None
