"""YOLOv8 ONNX via OpenCV DNN, without Torch at runtime.

Low-memory testing backend. Greedy IoU association is simpler than BoT-SORT;
IDs can fragment under occlusion. No goals or jersey recognition are inferred.
"""
from types import SimpleNamespace
import cv2
import numpy as np


class Array:
    def __init__(self,value):self.value=np.asarray(value)
    def cpu(self):return self
    def numpy(self):return self.value


class Boxes:
    def __init__(self,rows):
        a=np.asarray(rows,dtype=float).reshape(-1,7)
        self.xyxy,self.conf,self.cls,self.id=Array(a[:,:4]),Array(a[:,4]),Array(a[:,5]),Array(a[:,6])
    def __len__(self):return len(self.cls.value)


class LiteModel:
    names={0:'person',32:'sports ball'}
    def __init__(self,path):
        cv2.setNumThreads(1)
        self.net=cv2.dnn.readNetFromONNX(str(path))
        self.predictor=SimpleNamespace(trackers=[self]);self.reset()

    def reset(self):self.tracks={};self.next_id=1

    def track(self,frame,**kwargs):
        size=int(kwargs.get('imgsz',320));h,w=frame.shape[:2];scale=min(size/w,size/h)
        nw,nh=round(w*scale),round(h*scale);dx,dy=(size-nw)//2,(size-nh)//2
        image=np.full((size,size,3),114,np.uint8)
        image[dy:dy+nh,dx:dx+nw]=cv2.resize(frame,(nw,nh))
        self.net.setInput(cv2.dnn.blobFromImage(image,1/255.,(size,size),swapRB=True))
        output=np.asarray(self.net.forward())[0].T
        found=[]
        for cls in (0,32):
            mask=output[:,4+cls]>=.25;rows=output[mask]
            if not len(rows):continue
            boxes=np.column_stack((rows[:,0]-rows[:,2]/2,rows[:,1]-rows[:,3]/2,rows[:,2:4]))
            indices=cv2.dnn.NMSBoxes(boxes.tolist(),rows[:,4+cls].tolist(),.25,.5)
            for index in np.asarray(indices).ravel():
                x,y,bw,bh=boxes[index];coords=np.array([(x-dx)/scale,(y-dy)/scale,(x+bw-dx)/scale,(y+bh-dy)/scale])
                coords[[0,2]]=np.clip(coords[[0,2]],0,w);coords[[1,3]]=np.clip(coords[[1,3]],0,h)
                found.append((coords,float(rows[index,4+cls]),cls))
        for track in self.tracks.values():track['missed']+=1
        candidates=[]
        for i,(box,_,cls) in enumerate(found):
            for identity,t in self.tracks.items():
                if t['cls']!=cls:continue
                old=t['box'];lo=np.maximum(box[:2],old[:2]);hi=np.minimum(box[2:],old[2:]);area=np.maximum(0,hi-lo).prod()
                union=np.maximum(0,box[2:]-box[:2]).prod()+np.maximum(0,old[2:]-old[:2]).prod()-area
                iou=area/max(union,1e-9)
                if iou>=.2:candidates.append((iou,i,identity))
        matched={};used=set()
        for _,i,identity in sorted(candidates,reverse=True):
            if i not in matched and identity not in used:matched[i]=identity;used.add(identity)
        result=[]
        for i,(box,confidence,cls) in enumerate(found):
            identity=matched.get(i)
            if identity is None:identity=self.next_id;self.next_id+=1
            self.tracks[identity]={'box':box,'cls':cls,'missed':0}
            result.append([*box,confidence,cls,identity])
        self.tracks={k:v for k,v in self.tracks.items() if v['missed']<=8}
        return [SimpleNamespace(boxes=Boxes(result))]
