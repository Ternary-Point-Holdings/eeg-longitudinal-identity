"""Every number in the clock section, recomputed or read from the logged outputs, and searched for in main.tex."""
import json, re
B=__import__("pathlib").Path(__file__).resolve().parents[2].as_posix()+"/"; C=B+"brain_pilot/clock/confirm/"; H=B+"brain_pilot/clock/hidden-clock/"
tex=open(B+"paper/main.tex",encoding="utf8").read(); J=lambda p:json.load(open(p))
t,o,b,s,e=J(C+"test1_fcz.json"),J(C+"test1_orig.json"),J(C+"break1.json"),J(H+"summary.json"),J(H+"explore_stats.json"); w,c=J(C+"test2_swu.json"),J(C+"test2_cog.json"); f=J(B+"paper/scripts/clock_figure_data.json"); P="PRIMARY 4 pretrained"
flat={}
def walk(x,k=""):
    if isinstance(x,dict): [walk(v,k+"/"+str(q)) for q,v in x.items()]
    elif isinstance(x,list) and x and isinstance(x[0],(int,float)): flat[k]=x
walk(e); find=lambda *q:next(v for k,v in flat.items() if all(i in k for i in q))
S=lambda k,m=100:[m*s[k][q] for q in ("mean","lo","hi")]
E=[("clock",t["1a primary"],"85.8 82.0 89.4"),("lead",t["1a lead over it"],"24.9 16.8 33.2"),("loudness",t["1a loudness"][:1],"60.9"),("reve",t["1a reve"][:1],"93.7"),("ubm",t["1a ubm_base"][:1],"85.1"),("labram",t["1a labram"][:1],"83.9"),("cbramod",t["1a cbramod"][:1],"80.5"),
("classical",[t["1a coherence"][0],t["1a connectivity"][0]],"64.9 69.0"),("16-29",f["cog four, people 16-29"][:1],"88.7"),("orig ref",o["1a primary"][:1],"80.0"),("personal",t["1b ubm_base_mean"],"58.6 52.2 65.0"),("no loudness",b["loudness removed"][:1],"82.0"),("front",b["front electrodes only"][:1],"82.9"),("back",b["back electrodes only"][:1],"79.3"),
("reset",b["start of next week read as EARLIER than end of this week"][:1],"77.4"),("calendar",b["calendar: later week's start read as later (expect 50)"][:1],"50.0"),("AUC",[b["unpaired AUC (different people compared)"]],"0.67"),("position r",[f["position corr mean"]],"0.30"),("position p",[f["position p"]],"0.001"),("flip p",[t["1a p vs flipped"]],"0.0005"),
("swu inflation",w[P]["overstatement"],"3.6 2.2 4.9"),("cog inflation",c[P]["overstatement"],"0.6 -0.2 1.4"),("15 pairs",c["4 pretrained, all 15 pairs"]["overstatement"],"0.2 -0.1 0.6"),("balanced/reversed",[w[P]["balanced"][0],w[P]["reversed"][0]],"59.9 53.8"),
("S2>S1",S("pretrained S2>S1"),"89.4 84.8 93.5"),("S2>S3",S("pretrained S2>S3"),"72.1 64.8 79.0"),("S3>S1",S("pretrained S3>S1")[:1],"60.2"),("swu both",S("PRIMARY"),"80.7 76.0 85.2"),("swu classical",S("classical primary")[:1],"54.0"),("swu loudness",S("amplitude primary")[:1],"64.6"),
("twins",S("random twins primary")[:1],"65.6"),("twin gain",S("UBM+LaBraM pretrained minus random twins"),"14.8 9.6 20.0"),("0.5 Hz",S("highpass UBM+LaBraM primary")[:1],"77.1"),("no 0.5 Hz",S("UBM+LaBraM pretrained primary")[:1],"80.4"),("head-average",[100*find("head-average band power (FCz)","primary")[0]],"67.9")]
bad=0
for n,v,q in E:
    q=q.split(); ok=len(v)==len(q) and all(abs(x-float(y))<=.5*10**-len(y.split(".")[1])+1e-3*(len(y.split(".")[1])<2)+1e-9*1+(1e-4 if len(y.split(".")[1])>3 else 0) for x,y in zip(v,q)); intext=all(y in tex for y in q); bad+=not(ok and intext); print("ok " if ok and intext else "BAD",n,[round(x,4) for x in v],q)
print("mismatches",bad,"of",len(E))
