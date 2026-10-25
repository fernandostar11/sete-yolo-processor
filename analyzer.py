"""YOLO/BoT-SORT worker. Image coordinates are NOT court meters or jersey IDs."""
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import cv2
import numpy as np

PALETTE = {'laranja':'#f58425','azul':'#326cb3','rosa':'#eb66ac','verde':'#36a45b',
           'amarelo':'#eed231','vermelho':'#d93936','roxo':'#823cb0','branco':'#eeeeee','preto':'#252525'}


def download_video(video_id,start,end,directory):
    """Only a validated YouTube ID, no arbitrary URL or shell interpolation."""
    if not re.fullmatch(r'[A-Za-z0-9_-]{11}',video_id):raise ValueError('Invalid YouTube ID')
    path=Path(directory)/'clip.mp4'
    # On shared/free CPUs, FFmpeg's automatic thread count can consume more
    # memory than inference itself. Keep accurate cuts, but encode one thread
    # without audio (the detector only uses frames).
    light_args=['--downloader-args','ffmpeg_i:-threads 1',
                '--downloader-args','ffmpeg_o:-c:v libx264 -threads 1 -preset ultrafast -crf 28 -an'] if os.getenv('YOLO_BACKEND')=='opencv' else []
    subprocess.run([sys.executable,'-m','yt_dlp','--no-playlist','--no-progress','--no-warnings',
       '--retries','1','--socket-timeout','20','--max-filesize','300M',
       '--download-sections',f'*{start}-{end}','--force-keyframes-at-cuts',
       '-f','b[height<=720][ext=mp4]/bv[height<=720][ext=mp4]/b[height<=720]',
       '--remux-video','mp4',*light_args,'-o',str(path),'https://www.youtube.com/watch?v='+video_id],
       check=True,timeout=360,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    if not path.is_file() or path.stat().st_size>350*1024*1024:raise ValueError('Invalid downloaded clip')
    return path


def target_color(frame,box,color):
    colors=[v for k,v in PALETTE.items() if re.search(r'\b'+k+r'\b',color.lower())]
    # Common black/white trim is not sufficient to identify a multicolor uniform.
    if len(colors)>1:colors=[c for c in colors if c not in ('#eeeeee','#252525')]
    if not colors:return False
    x1,y1,x2,y2=map(float,box);w,h=x2-x1,y2-y1
    crop=frame[max(0,round(y1+.18*h)):min(frame.shape[0],round(y1+.52*h)),max(0,round(x1+.22*w)):min(frame.shape[1],round(x2-.22*w))]
    if crop.size==0 or min(crop.shape[:2])<3:return False
    lab=cv2.cvtColor(cv2.resize(crop,(12,12)).astype(np.float32)/255,cv2.COLOR_BGR2LAB).reshape(-1,3)
    prototypes=[]
    for color in colors:
        bgr=[int(color[i:i+2],16) for i in (5,3,1)]
        prototypes.append(cv2.cvtColor(np.float32([[bgr]])/255,cv2.COLOR_BGR2LAB)[0,0])
    distances=np.linalg.norm(lab[:,None]-np.asarray(prototypes)[None],axis=2)
    return bool((distances.min(axis=1)<30).mean()>=.4)


class Analyzer:
    def __init__(self):
        if os.getenv('YOLO_BACKEND')=='opencv':
            from lite import LiteModel
            self.model_path=os.getenv('YOLO_MODEL','yolov8n.onnx')
            self.device='cpu';self.imgsz=int(os.getenv('YOLO_IMGSZ','320'))
            self.sample_fps=min(5.,max(1.,float(os.getenv('YOLO_SAMPLE_FPS','2'))))
            self.model=LiteModel(self.model_path);self.person,self.ball=0,32
            return
        from ultralytics import YOLO
        import torch
        self.model_path=os.getenv('YOLO_MODEL','yolov8s.pt')
        self.device='0' if torch.cuda.is_available() else 'cpu'
        self.imgsz=int(os.getenv('YOLO_IMGSZ','640'))
        self.sample_fps=min(30.,max(1.,float(os.getenv('YOLO_SAMPLE_FPS','10'))))
        self.model=YOLO(self.model_path)
        names=self.model.names
        self.person=next(int(k) for k,v in names.items() if v=='person')
        self.ball=next(int(k) for k,v in names.items() if v=='sports ball')

    def process(self,params,progress,canceled):
        with tempfile.TemporaryDirectory(prefix='sete_yolo_') as directory:
            progress(1)
            path=download_video(params['video_id'],params['start'],params['end'],directory)
            return self.process_file(path,params,progress,canceled,directory)

    def process_file(self,path,params,progress,canceled,directory):
        import yaml
        if os.getenv('YOLO_BACKEND')!='opencv':import ultralytics
        for tracker in getattr(getattr(self.model,'predictor',None),'trackers',[]):tracker.reset()
        cap=(cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
             if os.getenv('YOLO_BACKEND')=='opencv' else cv2.VideoCapture(str(path)))
        frames=balls=source_index=0
        tracks,samples,votes={ },[],{}
        try:
            fps=cap.get(cv2.CAP_PROP_FPS);total=cap.get(cv2.CAP_PROP_FRAME_COUNT)
            if not cap.isOpened() or not math.isfinite(fps) or fps<=0:raise ValueError('Unreadable video')
            duration=params['end']-params['start']
            if total>0 and total/fps<duration-2:raise ValueError('Incomplete source range')
            stride=max(1,round(fps/self.sample_fps));effective_fps=fps/stride
            tracker=Path(directory)/'tracker.yaml'
            if os.getenv('YOLO_BACKEND')!='opencv':
                defaults=Path(ultralytics.__file__).parent/'cfg/trackers/botsort.yaml'
                config=yaml.safe_load(defaults.read_text());config.update(track_buffer=max(2,round(effective_fps*2)),with_reid=False)
                tracker.write_text(yaml.safe_dump(config))
            # Store at most 100 sparse snapshots; inference/tracking still run
            # at effective_fps. This bounds database and prompt sizes.
            sample_every=max(1,math.ceil(duration*effective_fps/100));previous_small=None;last_time=-1
            while True:
                if canceled():raise InterruptedError('Canceled')
                ok,frame=cap.read()
                if not ok:break
                index=source_index;source_index+=1
                if index/fps>=duration:break
                if index%stride:continue
                small=cv2.cvtColor(cv2.resize(frame,(192,108)),cv2.COLOR_BGR2GRAY)
                if previous_small is not None and cv2.absdiff(small,previous_small).mean()>38:
                    # Preserve global namespace after cuts by offsetting tracker IDs.
                    offset=max(tracks,default=0)+1
                    for t in self.model.predictor.trackers:t.reset()
                elif frames==0:offset=0
                previous_small=small
                result=self.model.track(frame,persist=True,tracker=str(tracker),classes=[self.person,self.ball],
                    device=self.device,imgsz=self.imgsz,conf=.10,iou=.5,quantize=16 if self.device!='cpu' else None,
                    save=False,verbose=False)[0]
                points=[];has_ball=False;boxes=result.boxes
                if boxes is not None and len(boxes):
                    ids=boxes.id.cpu().numpy().astype(int) if boxes.id is not None else None
                    for i,(box,cls) in enumerate(zip(boxes.xyxy.cpu().numpy(),boxes.cls.cpu().numpy().astype(int))):
                        has_ball|=cls==self.ball
                        if ids is None:continue
                        # Separate person/ball namespaces even if an association changes class.
                        identity=(int(ids[i])+offset)*2+int(cls==self.ball)
                        kind='ball' if cls==self.ball else 'person'
                        row=tracks.setdefault(identity,{'id':identity,'kind':kind,'team':'unknown','visible_frames':0})
                        row['visible_frames']+=1
                        if kind=='person':
                            yes,total_votes=votes.get(identity,(0,0));yes+=int(target_color(frame,box,params['color']));total_votes+=1
                            votes[identity]=(yes,total_votes)
                            row['team']='target' if yes>=3 and yes/total_votes>=.75 else 'unknown'
                        x1,y1,x2,y2=map(float,box)
                        x=((x1+x2)/2)/frame.shape[1];y=((y1+y2)/2 if kind=='ball' else y2)/frame.shape[0]
                        points.append({'id':identity,'x':round(min(1,max(0,x)),4),'y':round(min(1,max(0,y)),4)})
                timestamp=round(params['start']+index/fps,2)
                if frames%sample_every==0 and timestamp>last_time and len(samples)<100:
                    samples.append({'time':timestamp,'points':points[:24]});last_time=timestamp
                frames+=1;balls+=int(has_ball)
                if len(tracks)>200:raise ValueError('Tracking too fragmented; use a shorter segment')
                if frames%max(1,round(effective_fps))==0:progress(min(99,5+round(index/fps/duration*94)))
            if frames==0 or source_index/fps<duration-2:raise ValueError('Incomplete decoding')
        finally:cap.release()
        return {'schema':'sete-tracking/1','video_id':params['video_id'],'start':params['start'],'end':params['end'],
                'model':Path(self.model_path).name,'sample_fps':round(effective_fps,3),'processed_frames':frames,
                'ball_detected_fraction':round(balls/frames,4),'tracks':list(tracks.values()),'samples':samples}
