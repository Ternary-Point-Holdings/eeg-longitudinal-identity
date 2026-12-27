"""EXPLORATORY, after seeing Test 1a: can something dull explain the clock on COG-BCI?"""
import sys; OUTC="C:/Users/opnin/eeg-identity-paper/brain_pilot/clock/confirm/"; sys.path[:0]=[OUTC,"C:/Users/opnin/eeg-identity-paper/brain_pilot/clock/hidden-clock"]
from clock_common import *; from bench_common import boot
Q=torch.load(LD+"cogbci/feats_rest_fcz.pt",weights_only=False); F,amp,ch=Q["F"],Q["amp"].log().to(dev),Q["ch"]; SH=[c for c in DCH if c in ch]; CO={"EC":(0,2),"EO":(1,3)}; hit=lambda s:(s>0).double().cpu().numpy(); R={}
NM={"ubm_base":"ubm_base_pretrained_mean","labram":"labram_pretrained_mean","reve":"reve_pretrained_offfilt_mean"}; da=meta("labram","dortmund")[1].log().to(dev); H={}
def add(k,s): H.setdefault(k,[]).append(hit(s))
for m in FM:
    for ei,e in enumerate(EYES):
        X=remap(load(m,"dortmund",e),"electrode",DCH,SH).mean(2); b,x=[remap(F[Q["conds"][c]][m].to(dev),"electrode",ch,SH) for c in CO[e]]; sd=X.reshape(-1,X.shape[-1]).std(0)+1e-6; X=X/sd; sc=torch.cat([b,x]).reshape(-1,b.shape[-1]).std(0)+1e-6; b,x=b/sc,x/sc
        D=torch.cat([X[:,1]-X[:,0],X[:,3]-X[:,2]]); T=x-b; per=np.tile(np.arange(208),2)
        # loudness removed, coefficient learned on Dortmund changes between people (group mean removed)
        dl=torch.cat([da[:,1,ei]-da[:,0,ei],da[:,3,ei]-da[:,2,ei]]); c0=dl-dl.mean(); B=(c0@(D-D.mean(0)))/(c0@c0); cl=amp[...,CO[e][1]]-amp[...,CO[e][0]]; r=float(D.std()/D.std())
        w=fit_clock(D-dl[:,None]*B,per)["w"]; add("loudness removed",(T-cl[...,None]*B)@w)
        # plain group-mean difference, no ridge
        add("plain mean difference",T@D.mean(0))
        # one absolute score per recording, no pairing: can a threshold tell start from end across different people?
        w=fit_clock(D,per)["w"]; sb,sx=(b@w).flatten(),(x@w).flatten(); R.setdefault("unpaired AUC (different people compared)",[]).append(float((sx[:,None]>sb[None]).double().mean()))
        for nm,idx in (("front electrodes only",[i for i,c in enumerate(SH) if c[0]=="F" or c[:2]=="AF"]),("back electrodes only",[i for i,c in enumerate(SH) if c[0] in "PO"])):
            g=lambda Z:Z.reshape(*Z.shape[:-1],len(SH),-1)[...,idx,:].flatten(-2); add(nm,g(T)@fit_clock(g(D),per)["w"])
        # across weeks: start of week k+1 against end of week k (more calendar time, but earlier in the visit)
        add("start of next week read as EARLIER than end of this week",(x[:,:2]-b[:,1:])@w); add("calendar: later week's start read as later (expect 50)",(b[:,1:]-b[:,:2])@w)
for k,v in H.items(): R[k]=boot(np.mean([h.mean(1) for h in v],0))
R["unpaired AUC (different people compared)"]=round(float(np.mean(R["unpaired AUC (different people compared)"])),3)
for k,v in R.items(): log(k,v)
json.dump(R,open(OUTC+"break1.json","w"),indent=1)
