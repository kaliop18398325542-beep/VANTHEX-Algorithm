"""Constant-velocity Kalman filtering for axis-aligned image boxes."""
from __future__ import annotations
from dataclasses import dataclass
import math
from .nms import Detection, intersection_over_union
from .tracking import Track

@dataclass
class _Axis:
    x: float
    v: float
    p00: float
    p01: float
    p10: float
    p11: float

class KalmanBoxFilter:
    """Four independent constant-velocity filters for cx, cy, width and height.

    update() advances the filter by one measurement interval by default.
    Pass predict=False when the caller has already called predict() for that
    interval (as KalmanIoUTracker does for association).
    """
    def __init__(self, box, *, process_variance=1.0, measurement_variance=4.0,
                 initial_position_variance=10.0, initial_velocity_variance=100.0):
        values=(process_variance,measurement_variance,initial_position_variance,initial_velocity_variance)
        if any(not math.isfinite(v) or v<=0 for v in values):
            raise ValueError("variances must be finite and positive")
        self.q=float(process_variance)
        self.r=float(measurement_variance)
        z=self._measure(box)
        self.axes=[_Axis(v,0.0,initial_position_variance,0.0,0.0,initial_velocity_variance) for v in z]

    @staticmethod
    def _measure(box):
        x1,y1,x2,y2=box
        if any(not math.isfinite(v) for v in box) or x2<=x1 or y2<=y1:
            raise ValueError("box coordinates must be finite with positive dimensions")
        return ((x1+x2)/2,(y1+y2)/2,x2-x1,y2-y1)

    @staticmethod
    def _to_box(z):
        cx,cy,w,h=z
        w,h=max(w,1e-6),max(h,1e-6)
        return (cx-w/2,cy-h/2,cx+w/2,cy+h/2)

    @property
    def box(self):
        return self._to_box(tuple(a.x for a in self.axes))

    def predict(self, dt=1.0):
        if not math.isfinite(dt) or dt<=0:
            raise ValueError("dt must be finite and positive")
        for a in self.axes:
            p00=a.p00+dt*(a.p01+a.p10)+dt*dt*a.p11
            p01=a.p01+dt*a.p11
            p10=a.p10+dt*a.p11
            p11=a.p11
            a.x+=dt*a.v
            a.p00=p00+self.q*dt**4/4
            a.p01=p01+self.q*dt**3/2
            a.p10=p10+self.q*dt**3/2
            a.p11=p11+self.q*dt**2
        return self.box

    def update(self, box, *, dt=1.0, predict=True):
        if not math.isfinite(dt) or dt<=0:
            raise ValueError("dt must be finite and positive")
        if predict:
            self.predict(dt)
        z=self._measure(box)
        for a,m in zip(self.axes,z):
            innovation=m-a.x
            s=a.p00+self.r
            k0,k1=a.p00/s,a.p10/s
            old00,old01=a.p00,a.p01
            a.x+=k0*innovation
            a.v+=k1*innovation
            a.p00=max((1-k0)*old00,0.0)
            a.p01=(1-k0)*old01
            a.p10=a.p10-k1*old00
            a.p11=max(a.p11-k1*old01,0.0)
        return self.box

@dataclass
class _State:
    track_id: str
    label: str
    filt: KalmanBoxFilter
    score: float
    hits: int=1
    age: int=1
    missed: int=0

class KalmanIoUTracker:
    """Class-aware greedy IoU association with Kalman box prediction."""
    def __init__(self, *, iou_threshold=0.3, max_age=2, min_hits=1,
                 process_variance=1.0, measurement_variance=4.0):
        if not math.isfinite(iou_threshold) or not 0<=iou_threshold<=1:
            raise ValueError("iou_threshold must be within [0, 1]")
        if max_age<0 or min_hits<1:
            raise ValueError("max_age must be non-negative and min_hits positive")
        KalmanBoxFilter((0,0,1,1),process_variance=process_variance,
                        measurement_variance=measurement_variance)
        self.threshold=float(iou_threshold)
        self.max_age,self.min_hits=max_age,min_hits
        self.q,self.r=process_variance,measurement_variance
        self._tracks={}
        self._next=1

    def reset(self):
        self._tracks.clear()
        self._next=1

    def update(self, detections, *, dt=1.0):
        if not math.isfinite(dt) or dt<=0:
            raise ValueError("dt must be finite and positive")
        current=tuple(detections)
        predicted={k:s.filt.predict(dt) for k,s in self._tracks.items()}
        pairs=[]
        for key in sorted(self._tracks):
            state=self._tracks[key]
            b=predicted[key]
            pred=Detection("pred-"+key,state.label,*b,state.score)
            for i,d in enumerate(current):
                if state.label==d.label:
                    overlap=intersection_over_union(pred,d)
                    if overlap>=self.threshold:
                        pairs.append((-overlap,key,i))
        pairs.sort()
        used_tracks,set_dets=set(),set()
        for _,key,i in pairs:
            if key in used_tracks or i in set_dets:
                continue
            s=self._tracks[key]; d=current[i]
            s.filt.update((d.x1,d.y1,d.x2,d.y2),dt=dt,predict=False)
            s.score=d.score; s.hits+=1; s.age+=1; s.missed=0
            used_tracks.add(key); set_dets.add(i)
        for key in list(self._tracks):
            if key not in used_tracks:
                s=self._tracks[key]; s.age+=1; s.missed+=1
                if s.missed>self.max_age:
                    del self._tracks[key]
        for i,d in enumerate(current):
            if i not in set_dets:
                key="kalman-%06d"%self._next; self._next+=1
                self._tracks[key]=_State(key,d.label,
                    KalmanBoxFilter((d.x1,d.y1,d.x2,d.y2),
                    process_variance=self.q,measurement_variance=self.r),d.score)
        return tuple(Track(k,s.label,s.filt.box,s.score,s.hits,s.age,s.missed)
                     for k,s in sorted(self._tracks.items(),key=lambda item:(item[1].missed>0,item[0])))

    def confirmed_tracks(self):
        return tuple(Track(k,s.label,s.filt.box,s.score,s.hits,s.age,s.missed)
                     for k,s in sorted(self._tracks.items()) if s.hits>=self.min_hits)
