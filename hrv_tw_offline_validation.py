#!/usr/bin/env python3
"""Offline research only. No CAN output, no SSH, no installation, no vehicle
configuration writes. Fit a local steering response model from recorded commands.
Requires Python 3.10+, numpy, pandas, scipy; for .zst inputs pycapnp, zstandard.
See --help. Results are NOT validated vehicle tuning or safety certification.
"""
from __future__ import annotations
import argparse
import json
import struct
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear

BASE_COMMIT = "4cbaf87aa42dba546c8b9cc019bf1a6a6733d2e7"
DT = 0.05
SPEED_KNOTS = np.array([5., 15., 25., 35., 50., 70., 90.])  # km/h
N = len(SPEED_KNOTS)
REQUIRED = ["t", "v", "angle", "out", "lat", "pressed", "desang",
            "i", "f", "offset", "req"]

def complete_capnp_prefix(data: bytes) -> int:
    pos = 0
    while pos + 8 <= len(data):
        count = struct.unpack_from("<I", data, pos)[0] + 1
        if count > 512:
            break
        header = 4 * (1 + count + (1 + count) % 2)
        if pos + header > len(data):
            break
        sizes = struct.unpack_from("<" + "I" * count, data, pos + 4)
        end = pos + header + 8 * sum(sizes)
        if end > len(data):
            break
        pos = end
    return pos

def decode_rlog(path: Path, source: Path) -> tuple[pd.DataFrame, dict]:
    import capnp
    import zstandard
    cereal = source / "openpilot/cereal"
    car = source / "opendbc_repo/opendbc/car"
    schema = capnp.load(str(cereal / "log.capnp"), imports=[str(cereal), str(car)])
    with path.open("rb") as stream:
        with zstandard.ZstdDecompressor().stream_reader(stream) as reader:
            raw = reader.read()
    stop = complete_capnp_prefix(raw)
    groups = {k: [] for k in ("carState", "controlsState", "carOutput", "carControl", "vehicleParameters")}
    commit = fingerprint = None
    for e in schema.Event.read_multiple_bytes(raw[:stop]):
        name = e.which()
        t = e.logMonoTime / 1e9
        d = getattr(e, name)
        if name == "initData":
            commit = str(d.gitCommit)
        elif name == "carParams":
            fingerprint = str(d.carFingerprint)
        elif name == "carState":
            groups[name].append((t,d.vEgo*3.6,d.steeringAngleDeg,d.steeringPressed,d.canValid))
        elif name == "controlsState" and d.lateralControlState.which() == "pidState":
            p = d.lateralControlState.pidState
            groups[name].append((t,p.steeringAngleDesiredDeg,p.i,p.f))
        elif name == "carOutput":
            groups[name].append((t,d.actuatorsOutput.torque))
        elif name == "carControl":
            groups[name].append((t,d.latActive,d.actuators.torque))
        elif name == "vehicleParameters":
            groups[name].append((t,d.angleOffsetDeg))
    if commit != BASE_COMMIT or fingerprint != "HONDA_HRV_3G":
        raise ValueError(f"{path.name}: unverified/incompatible version or vehicle ({commit}, {fingerprint})")
    columns = {
        "carState": ["t","v","angle","pressed","canValid"],
        "controlsState": ["t","desang","i","f"],
        "carOutput": ["t","out"],
        "carControl": ["t","lat","req"],
        "vehicleParameters": ["t","offset"],
    }
    frames = {n: pd.DataFrame(groups[n],columns=columns[n]).sort_values("t").drop_duplicates("t") for n in groups}
    base = frames["carState"]
    for n in ("controlsState","carOutput","carControl","vehicleParameters"):
        base = pd.merge_asof(base,frames[n],on="t",direction="nearest",
                             tolerance=0.15 if n=="vehicleParameters" else 0.03)
    base["lat"] = base["lat"].fillna(False) & base["canValid"].fillna(False)
    return base, {"commit":commit,"car":fingerprint,"discarded_incomplete_bytes":len(raw)-stop}

def load(path: Path, source: Path | None) -> tuple[dict, dict]:
    if path.suffix == ".csv":
        frame = pd.read_csv(path)
        meta = {"input":"CSV; version and provenance not independently verified"}
    else:
        if source is None:
            raise ValueError("--source is required for .zst inputs")
        frame, meta = decode_rlog(path,source.resolve())
    frame=frame.sort_values("t").drop_duplicates("t").dropna(subset=REQUIRED)
    if len(frame)<200:
        raise ValueError(f"{path.name}: insufficient samples")
    # Do not bridge missing periods. Mark any grid sample far from a recorded timestamp invalid.
    t0=frame.t.to_numpy()
    t=np.arange(t0[0],t0[-1],DT)
    a={k:np.interp(t,t0,frame[k].astype(float)) for k in REQUIRED if k!="t"}
    a["t"]=t-t[0]
    idx=np.minimum(np.searchsorted(t0,t),len(t0)-1)
    idx2=np.maximum(idx-1,0)
    close=np.minimum(abs(t-t0[idx]),abs(t-t0[idx2]))<=.025
    a["omega"]=np.r_[0,np.diff(a["angle"])/DT]
    active=(a["lat"]>.99)&(a["pressed"]<.01)&close
    # Discard transition samples and nearby driver overrides.
    a["ok"]=np.convolve(active.astype(int),np.ones(13,dtype=int),"same")==13
    return a, meta

def features(speed,omega,u,angle):
    weights=np.stack([np.interp(speed,SPEED_KNOTS,np.eye(N)[j]) for j in range(N)],axis=-1)
    return np.concatenate([weights*np.expand_dims(x,axis=-1) for x in (omega,30*np.asarray(u),.5*np.asarray(angle))],axis=-1)

def fit(records):
    X,Y=[],[]
    for a in records:
        j=np.arange(1,len(a["t"])-1)
        j=j[a["ok"][j]&a["ok"][j+1]]
        X.append(features(a["v"][j],a["omega"][j],a["out"][j],a["angle"][j]-a["offset"][j]))
        Y.append(a["omega"][j+1])
    X=np.concatenate(X);Y=np.concatenate(Y)
    if len(Y)<500:
        raise ValueError("Insufficient usable training data")
    # Nonnegative damping memory/input response and nonpositive restoring angle term.
    R=np.zeros((3*(N-1),3*N))
    for k in range(3):
        for j in range(N-1):
            R[k*(N-1)+j,k*N+j:k*N+j+2]=[1,-1]
    result=lsq_linear(np.vstack((X,4*R,.5*np.eye(3*N))),np.r_[Y,np.zeros(len(R)+3*N)],
                      bounds=(np.r_[np.zeros(2*N),np.full(N,-np.inf)],
                              np.r_[np.full(N,.999),np.full(N,np.inf),np.zeros(N)]))
    if not result.success:
        raise RuntimeError("Model fit did not converge")
    return result.x, len(Y)

def rollout(a,p,j0,j1,scale=None):
    angle=a["angle"][j0];omega=a["omega"][j0]
    req=a["req"][j0]; u=a["out"][j0]; integ=a["i"][j0]
    yy=[angle]; rr=[req]
    for j in range(j0,j1):
        if scale is None:
            u=a["out"][j]  # recorded command, no closed-loop simulation
        else:
            e=a["desang"][j]-angle
            # VIRTUAL gain sensitivity ONLY, never a calibration recommendation.
            # Keep high-speed gain unchanged. Logged target/feedforward treated as exogenous.
            blend=np.clip((a["v"][j]-30)/10,0,1)
            kp=.8*(scale+(1-scale)*blend)
            if abs(req-u)<=.01 and a["v"][j]>=18 and a["pressed"][j]<.01:
                trial=integ+.24*DT*e; total=kp*e+trial+a["f"][j]
                integ=np.clip(trial,integ if total< -1 else -1,integ if total>1 else 1)
            req=np.clip(kp*e+integ+a["f"][j],-1,1)
            u+=np.clip(req-u,-3*DT,3*DT)
        omega=float(features(a["v"][j],omega,u,angle-a["offset"][j])@p)
        angle+=DT*omega
        yy.append(angle);rr.append(req)
    return np.array(yy),np.array(rr)

def rmse(x):
    return float(np.sqrt(np.mean(np.square(x))))

def evaluate(a,p):
    # Independent 2-second blocks assess model tracking with recorded torque.
    errors=[]
    for j in range(5,len(a["t"])-40,40):
        if a["ok"][j:j+41].all():
            y,_=rollout(a,p,j,j+40)
            errors.extend(y-a["angle"][j:j+41])
    # 5-second closed-loop blocks; split by average speed without claiming matched conditions.
    out={}
    for label,lo,hi in [("low",0,30),("transition",30,40),("higher",40,200)]:
        bas=[]; target=[]; requested=[]
        sims={str(s):[[],[]] for s in (1.,.75,.5,.25)}
        for j in range(5,len(a["t"])-100,100):
            sl=slice(j,j+101)
            if not a["ok"][sl].all() or not (lo<=np.mean(a["v"][sl])<hi):
                continue
            bas.extend(a["angle"][sl]);target.extend(a["desang"][sl]);requested.extend(a["req"][sl])
            for scale in (1.,.75,.5,.25):
                y,r=rollout(a,p,j,j+100,scale)
                sims[str(scale)][0].extend(y);sims[str(scale)][1].extend(r)
        if not bas:continue
        b=np.array(bas);d=np.array(target);req=np.array(requested)
        rows={}
        for scale,(y,r) in sims.items():
            yy=np.array(y);rr=np.array(r)
            rows[scale]={"mean_abs_tracking_error_deg":float(np.mean(abs(yy-d))),
                         "near_limit_fraction":float(np.mean(abs(rr)>=.95)),
                         "baseline_waveform_rmse_deg":rmse(yy-b) if scale=="1.0" else None}
        out[label]={"samples_20hz_including_block_boundaries":len(b),
            "recorded_mae_deg":float(np.mean(abs(b-d))),
            "recorded_near_limit_fraction":float(np.mean(abs(req)>=.95)),
            "virtual_scenarios":rows}
    return {"recorded_torque_rollout_rmse_deg":rmse(errors) if errors else None,
            "evaluated_2s_samples":len(errors),"closed_loop_virtual":out}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source",type=Path,help="local checkout of the matching openpilot source for rlog decoding")
    ap.add_argument("--train",nargs="+",type=Path,required=True,help="separate training logs or decoded CSVs")
    ap.add_argument("--test",nargs="+",type=Path,required=True,help="different held-out logs or CSVs")
    ap.add_argument("--report",type=Path,required=True,help="local output JSON; do not publish your private drive data")
    args=ap.parse_args()
    if set(p.resolve() for p in args.train)&set(p.resolve() for p in args.test):
        ap.error("Training and test files must be disjoint")
    trains=[load(p,args.source) for p in args.train]
    tests=[load(p,args.source) for p in args.test]
    p,n=fit([a for a,_ in trains])
    results={"status":"RESEARCH ONLY - NOT VALIDATED FOR VEHICLE DEPLOYMENT",
        "notes":["Simplified speed-dependent angle-rate model, 20 Hz resampling.",
                 "Closed-loop calculation holds the recorded model target and feedforward fixed; actual AI feedback would change.",
                 "No physical EPS torque measurements, no independent safety certification, no vehicle code changes.",
                 "Virtual scale sensitivity is not a recommended setting. Higher-speed curve unchanged by construction, not proof of real-world stability."],
        "training_samples":n,"training_metadata":[meta for _,meta in trains],
        "test":[{"test_index":j+1,"metadata":meta,**evaluate(a,p)} for j,(a,meta) in enumerate(tests)]}
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text(json.dumps(results,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("Offline report written:",args.report)
    print("No vehicle files or connections were modified. Do not deploy gains from this report.")
if __name__=="__main__":
    main()
