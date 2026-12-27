import sys, itertools, glob; sys.path.insert(0,"C:/Users/opnin/eeg-identity-paper/brain_pilot/clock/confirm")
from bench_common import *; import scipy.io as sio
CB=BP+"local_data/cogbci/"; fs=sorted(glob.glob(CB+"feats_tasks_fcz_*.pt")); F={}; pres=None
for f in fs:
    q=torch.load(f,weights_only=False); pres=q["present"].numpy() if pres is None else pres&q["present"].numpy(); C=q["conds"]
    for c in C: F.setdefault(c,{}).update(q["F"][c])
log("files",len(fs),"features",sorted(F[C[0]]),"missing recordings",int((~pres).sum()))
nb=sio.loadmat(CB+"meta/notebook.mat",squeeze_me=True,struct_as_record=False)["notebook"]; CODE={"twoback":3,"oneback":4,"zeroback":5,"matbeasy":6,"matbmed":7,"matbdiff":8}
POS={c:np.array([[list(getattr(getattr(nb,f"SBJ_{i+1}"),f"SESS_{s+1}").Order).index(CODE[c]) for s in range(3)] for i in range(29)]) for c in C}
M={"ubm_base":"ubm_base","labram":"labram","cbramod":"cbramod","reve":"reve","ubm_base_random":"ubm_base_random","labram_random":"labram_random","band_power":"band_power_car","connectivity":"connectivity_car","coherence":"coh_complex_car"}
FM=list(M)[:4]; PRIM=[("zeroback","oneback"),("oneback","twoback"),("zeroback","twoback"),("matbeasy","matbmed"),("matbmed","matbdiff"),("matbeasy","matbdiff")]; PAIRS=PRIM+[p for p in itertools.combinations(C,2) if p not in PRIM and p[::-1] not in PRIM]
odd={(1,0),(4,1),(8,0),(11,1)}; n=29; per={}; REPS=10; info={}      # sessions where the notes say a task was redone or moved
for m,k in M.items():
    X={c:F[c][k].to(dev) for c in C}
    for A,B in PAIRS:
        ci,cj=C.index(A),C.index(B); S=[(i,s) for i in range(n) for s in range(3) if pres[i,s,ci] and pres[i,s,cj]]; P=np.array(S); early=POS[A][P[:,0],P[:,1]]<POS[B][P[:,0],P[:,1]]; info[f"{A}-{B}"]=[int(early.sum()),int((~early).sum()),round(float(np.abs(POS[A]-POS[B]).mean()),2)]
        XA,XB=X[A][P[:,0],P[:,1]],X[B][P[:,0],P[:,1]]; acc={}
        for rep in range(REPS):
            pm=np.random.default_rng(100+rep).permutation(n); rs=np.random.default_rng(900+rep)
            for f in range(4):
                te=np.isin(P[:,0],pm[f::4]); a=rs.permutation(np.where(~te&early)[0]); b=rs.permutation(np.where(~te&~early)[0]); N=min(len(a),len(b)); N-=N%2; h=N//2
                arms={"fixed0":a[:N],"fixed1":b[:N],"bal0":np.r_[a[:h],b[:h]],"bal1":np.r_[a[h:N],b[h:N]]}; T=[np.where(te&early)[0],np.where(te&~early)[0]]; y=torch.cat([torch.ones(N),-torch.ones(N)]).to(dev)
                for arm,ix in arms.items():
                    out=ridge(torch.cat([XA[ix],XB[ix]]),y,[torch.cat([XA[t],XB[t]]) for t in T])
                    for q_,t in enumerate(T):
                        ye=torch.cat([torch.ones(len(t)),-torch.ones(len(t))]).to(dev); ok=(torch.sign(out[q_])==ye).double().cpu().numpy(); lab="balanced" if arm[:3]=="bal" else "fixed" if int(arm[-1])==q_ else "reversed"
                        v=acc.setdefault(lab,np.zeros((2,n))); np.add.at(v[0],np.r_[P[t,0],P[t,0]],ok); np.add.at(v[1],np.r_[P[t,0],P[t,0]],1.)
        for lab,v in acc.items(): per[f"{m}|{A}-{B}|{lab}"]=(v[0]/np.maximum(v[1],1)).tolist()
    log(m,{f"{A}-{B}":[round(100*float(np.mean(per[f"{m}|{A}-{B}|{l}"])),1) for l in ("fixed","balanced","reversed")] for A,B in PRIM})
json.dump(per,open(OUT+"test2_cog_perperson.json","w")); g=lambda ms,arm,ps=PRIM:np.mean([per[f"{m}|{a}-{b}|{arm}"] for m in ms for a,b in ps],0); R={"sessions A first / B first / mean distance":info}
for lab,ms,ps in [("PRIMARY 4 pretrained",FM,PRIM),("4 pretrained, n-back",FM,PRIM[:3]),("4 pretrained, MATB",FM,PRIM[3:]),("4 pretrained, all 15 pairs",FM,PAIRS),("untrained twins",["ubm_base_random","labram_random"],PRIM),("classical",["band_power","connectivity","coherence"],PRIM)]+[(m,[m],PRIM) for m in M]:
    R[lab]=dict(fixed=boot(g(ms,"fixed",ps)),balanced=boot(g(ms,"balanced",ps)),reversed=boot(g(ms,"reversed",ps)),overstatement=boot(g(ms,"fixed",ps)-g(ms,"balanced",ps))); log(lab,R[lab])
sw=json.load(open(OUT+"test2_swu.json"))["PRIMARY 4 pretrained"]["overstatement"]; co=R["PRIMARY 4 pretrained"]["overstatement"]
R["VERDICT"]="PASS" if min(sw[0],co[0])>=5 and min(sw[1],co[1])>0 else "FAIL" if min(sw[0],co[0])<2 else "IN BETWEEN"; log("SWU",sw,"COG-BCI",co,R["VERDICT"]); json.dump(R,open(OUT+"test2_cog.json","w"),indent=1)
