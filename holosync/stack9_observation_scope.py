"""Separate task candidates from other colour observations after OTS fusion.

This is a veto for the surveyed Home-to-Home planner, not a human detector.
The colour cameras cannot prove absence of a person. A rejected candidate
still has to be checked against the arm and tool, independently of colour.
"""
from collections import Counter
from functools import cached_property
import math

import numpy as np
from scipy.spatial.transform import Rotation

from .rgb_stack9 import COLORS, cube_count, observed_stacks, matches_stack_task
from .stack9_reviewed_layout import registered_layout
from .stack9_station_profile import KIND, context, survey_for
from .station_init import DEFAULT_STATION, read_json
from .twin_arm import _model, arm_capsules, arm_fk


def _arm_bounds():
    """Bound every capsule for any joint angles, not just one IK solution.

    Pick a point on each revolute axis (metres along that axis). The distance
    to the next axis point and the distance to either endpoint on the same
    link are invariant. The sum bounds every chord. Centres on the axes make
    a tighter bound than travelling via the URDF frame origins at the elbow.
    """
    q=np.zeros(7)
    frames=arm_fk(q)
    axes=_model()[1]
    offsets=(.210,-.030,.060,-.005,-.060,.040,.030)
    refs=[]
    for i,(axis,offset) in enumerate(zip(axes,offsets,strict=True),1):
        frame=frames[f"link{i}"]
        refs.append(frame[:3,3]+frame[:3,:3]@axis*offset)
    lengths=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(refs,axis=0),axis=1))]
    limits=[]
    for i,(name,a,b,r) in enumerate(arm_capsules(q)):
        if name!=("rizon_base_link" if i==0 else f"rizon_link{i}") or not r>0:
            raise ValueError("Unbound Rizon link")
        j=max(0,i-1)
        limits.append(1000*(lengths[j]+max(math.dist(a,refs[j]),math.dist(b,refs[j]))+r))
    if len(limits)!=8 or not np.isfinite(limits).all():
        raise ValueError("Incomplete Rizon geometry")
    return np.asarray(refs[0])*1000,np.asarray(limits)


class _Separation:
    """Conservative static over-approximation of every approved transfer.

    All nominal TCP segments are straight, within the convex hull of Home
    and the inset source/destination surfaces up to the transit plane. Each
    tool component sweeps that entire box. No assumptions about cube order,
    visible targets, or the future choice of source enter this test.
    """
    def __init__(self,layout,survey):
        from .home_recovery_geometry import prepare_entry_model
        from .stack9_home_arm import _expanded_tool
        from .stack9_nominal import BIAS
        from .twin_tool import Tool
        robot=read_json(DEFAULT_STATION)["robot"]
        (base,home,_),binding=context(layout,robot["gripper_geometry"])
        self.base=base
        wc=base.compose(survey.ots_from_workcell)
        local=wc.inverse().compose(home)
        model=_expanded_tool(prepare_entry_model(),binding)
        tool=Tool()
        if not model.surveyed or binding["scope"]!="stack12_surveyed_panels":
            raise ValueError("Unverified transfer envelope")
        self.shoulder,self.links=_arm_bounds()
        side=1000*layout["cube_side_m"]
        # Same extra 100 mm exclusion band, model allowance and full cube
        # sphere as remote_cube_proof. They are not personnel protection.
        self.reserve=100.+max(10.,model.margin_m*1000)+math.sqrt(3)*side/2
        rim=survey.perimeter[:,:2]
        inset=side/math.sqrt(2)+1000*tool.margin
        h=np.asarray(local.position)*1000
        upper=float(layout["transit_wc_height_mm"])
        if abs(h[2]-upper)>1.e-5:
            raise ValueError("Unexpected transfer height")
        # Extend downward without limit. Restrict only to the proven upper
        # plane. Include the entire straight path to the off-panel Home.
        low=np.r_[np.minimum(rim.min(0)+inset,h[:2]),-np.inf]
        high=np.r_[np.maximum(rim.max(0)-inset,h[:2]),max(h[2],upper)]
        rot=(Rotation.from_quat(local.rotation)*
             Rotation.from_euler("z",tool.mount_yaw_deg,degrees=True)).as_matrix()
        # Include the wrist/markers, socket bodies, all possible finger curls,
        # and the swept payload offset in either direction.
        centers=np.vstack((model.centers,model.finger_roots,np.zeros(3)))*1000
        halves=np.vstack((model.halves,np.zeros_like(model.finger_roots),np.zeros(3)))*1000
        payload=abs(layout["grasp_above_support_mm"]-side/2)+math.hypot(side,side/2)+math.hypot(*BIAS)
        radii=np.r_[np.zeros(len(model.centers)),
                    np.full(len(model.finger_roots),1000*model.finger_reach_m),payload]
        # Enclose rotations through the 1 degree Home tolerance, including
        # the 0.25 degree command lock and return, and 2 mm position tolerance.
        chord=2*math.sin(math.radians(1.)/2)
        self.pad=radii+2.+chord*np.linalg.norm(np.abs(centers)+halves,axis=1)
        extent=halves@np.abs(rot).T
        self.low=low+centers@rot.T-extent
        self.high=high+centers@rot.T+extent
        if (not np.isfinite(self.high).all() or not np.isfinite(self.low[:,:2]).all()
                or not np.isfinite(self.pad).all() or (self.low>self.high).any()):
            raise ValueError("Invalid transfer hull")

    def gaps(self,xyz_mm,wc_mm):
        p=1000*np.asarray(self.base.point(np.asarray(xyz_mm)*.001))
        arm=np.linalg.norm(p-self.shoulder)-self.links.max()-self.reserve
        delta=np.maximum(0.,np.maximum(self.low-wc_mm,wc_mm-self.high))
        tool=(np.linalg.norm(delta,axis=1)-self.pad).min()-self.reserve
        return dict(arm_gap_mm=float(arm),tool_gap_mm=float(tool),reserve_mm=float(self.reserve),
                    minimum_gap_mm=float(min(arm,tool)),model="surveyed_transfer_hull",
                    person_checked=False,motion_authorized=False)


class ObservationScope:
    """One instance per camera session. The original research output stays intact."""
    def __init__(self,layout):
        self.layout=registered_layout(layout)
        self.active=self.layout.get("layout_kind")==KIND
        if not self.active:
            return
        self.survey=survey_for(self.layout)
        self.inverse=self.survey.ots_from_workcell.inverse()
        self.rot=Rotation.from_quat(self.inverse.rotation).as_matrix()
        self.shift=np.asarray(self.inverse.position)*1000
        self.side=1000*self.layout["cube_side_m"]
        tol=self.layout["observation_tolerance_m"]
        self.planar=self.side/math.sqrt(2)+1000*tol["planar"]
        self.height=1000*tol["height"]
        self.ceiling=self.side*len(self.layout["layers_bottom_to_top"])+self.height
        self.planes=np.array([self.survey.planes[k]["z_from_xy1"] for k in ("left","right")])
        self.ring=self.survey.perimeter[:,:2]
        self.edges=np.roll(self.ring,-1,axis=0)-self.ring
        self.square=np.sum(self.edges**2,axis=1)

    @cached_property
    def envelope(self):
        return _Separation(self.layout,self.survey)

    def _geometry(self,xyz):
        wc=xyz@self.rot.T+self.shift
        coef=self.planes[(wc[:,0]>=self.survey.split_x_mm).astype(int)]
        h=wc[:,2]-np.sum(wc[:,:2]*coef[:,:2],axis=1)-coef[:,2]
        # Exact signed distance to the ordered, possibly concave panel polygon.
        d=wc[:,None,:2]-self.ring
        t=np.clip(np.sum(d*self.edges,axis=2)/self.square,0.,1.)
        edge=np.sqrt(np.sum((d-t[:,:,None]*self.edges)**2,axis=2).min(1))
        y=d[:,:,1]
        cross=(y<0)!=(wc[:,1,None]<np.roll(self.ring[:,1],-1))
        hit=d[:,:,0]<y*self.edges[:,0]/np.where(self.edges[:,1]!=0,self.edges[:,1],1.)
        inside=np.sum(cross & hit,axis=1)%2
        return wc,h,np.where(inside,edge,-edge)

    def classify(self,tracks):
        if not tracks or not self.active:
            return {}
        xyz=np.array([t["xyz_mm"] for t in tracks],dtype=float)
        if xyz.shape!=(len(tracks),3) or not np.isfinite(xyz).all():
            raise ValueError("Invalid OTS observation")
        wc,height,edge=self._geometry(xyz)
        other={}
        for i in np.flatnonzero((edge < -self.planar)|(height > self.ceiling)|(height < -self.height)):
            region="outside_panel" if edge[i]<-self.planar else "outside_stack_height"
            proof=self.envelope.gaps(xyz[i],wc[i])
            # A high return over the panel is always a veto. No positive
            # inside or near the task gets cleared by merely losing sight.
            clear=(region=="outside_panel" and all(math.isfinite(proof[k]) and proof[k]>1.e-6
                                                  for k in ("arm_gap_mm","tool_gap_mm")))
            other[int(i)]=dict(tracks[i],region=region,height_mm=float(height[i]),
                edge_mm=float(edge[i]),classification="possible_hand_or_object",
                separation=proof,blocked=not clear)
        return other

    def apply(self,row):
        if (not self.active or not row.get("tracks")
                or row.get("status") in ("frame_mismatch","no_fresh_scene")):
            return row
        if any(row.get(k,self.layout[k])!=self.layout[k] for k in ("frame","calibration_id")) or (
                row.get("frame_id",self.layout["frame"])!=self.layout["frame"]):
            raise ValueError("Wrong OTS calibration for task classification")
        other=self.classify(row["tracks"])
        if not other:
            return row
        tracks=[t for i,t in enumerate(row["tracks"]) if i not in other]
        risk=[t for t in other.values() if t["blocked"]]
        counts=Counter(t["color"] for t in tracks)
        stacks=observed_stacks(tracks,np.asarray(self.layout["table_normal_xyz"]),self.side)
        exact=len(tracks)==cube_count(self.layout)==len({t["object_id"] for t in tracks})
        # Classification can remove extras, never create a new match inside
        # a site. The site tests remain the original per-layer observations.
        sites=row.get("sites",())
        goal=bool(not risk and exact and len(sites)==len(self.layout["sites"])
                  and all(s["matched"] for s in sites) and all(counts[c]==len(sites) for c in COLORS))
        return dict(row,tracks=tracks,raw_counts=dict(row["counts"]),counts={c:counts[c] for c in COLORS},
                    observed_stacks=stacks,complete=goal,
                    order_complete=bool(not risk and exact and matches_stack_task(stacks,self.layout)),
                    status="external_obstacle" if risk else "all_layers_observed" if goal else "in_progress",
                    non_task_observations=list(other.values()),obstacle_conflicts=risk)
