"""Checks behind the 2026-12-15 review corrections to the S2 result in SCORING.md: pick changes per
version step, run-to-run maxima, the Qwen (48,16) twice-measured sensitivity, distinct-neighbour counts,
other local minima. PYTHONPATH=<pulplib> .venv/bin/python wip/verify_s2_review.py"""
import sys, os, glob, statistics
REPO=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0]=[os.path.join(REPO,"mig_pp","milp"),REPO]
import s1_lists, s2_fresh24_split_order as run1, s2_lists, s2_run2_lists as r2, s1_stageC_lists as stc
L=os.path.expanduser("~/Desktop/AP/logs")
R1=glob.glob(L+"/s2_fresh24/runs/*")[0]; R2=glob.glob(L+"/s2_run2/runs/*")[0]
m1,m2=s1_lists.read_run(R1),s1_lists.read_run(R2)
data={}
for mm in (m1,m2):
    for k,e in mm.items():
        for s,v in e["splits"].items(): data.setdefault(k,{}).setdefault(s,[]).extend(v)
fresh=[k for k in data if k[1][0] in (24,48)]
P=run1.PICKS
print("1) pick changes")
for a,b in (("v1","control1"),("control1","control2"),("control2","v11"),("v11","v12")):
    ch=[(k, P[k[0]][k[1]][a], P[k[0]][k[1]][b]) for k in sorted(fresh) if list(P[k[0]][k[1]][a])!=list(P[k[0]][k[1]][b])]
    print(f"  {a}->{b}: {len(ch)}", ch)
print("2) max run1/run2 diff")
dd=[]
for k in fresh:
    a,b=m1.get(k,{}).get("splits",{}),m2.get(k,{}).get("splits",{})
    for s in set(a)&set(b): dd.append((abs(statistics.median(b[s])/statistics.median(a[s])-1)*100,k,s))
dd.sort(reverse=True); print("  ",dd[:4])
k=("qwen_14b",(48,16)); d=data[k]; med={s:statistics.median(v) for s,v in d.items()}
best=min(med,key=med.get); pk=tuple(P[k[0]][k[1]]["v12"])
print("  qwen 48,16 best",best,"runs",len(d[best]),d[best],"v12",pk,d[pk])
two={s:v for s,v in med.items() if len(d[s])>=2}; b2=min(two,key=two.get)
print("  best among >=2 runs",b2,f"v12 regret vs it {(med[pk]/two[b2]-1)*100:.2f}%")
# how many fresh bests have one run only
print("  fresh bests with 1 run:",[(k,min(data[k],key=lambda s:statistics.median(data[k][s]))) for k in fresh if len(data[k][min(data[k],key=lambda s:statistics.median(data[k][s]))])<2])
def uniq_nb(s,model,pair):
    f=r2.fits_for(model); return sorted({tuple(x) for x in s2_lists.neighbours(s) if f(x,pair) and tuple(x)!=tuple(s)})
print("3) unique neighbour counts, fresh unverified")
for k in fresh:
    med={s:statistics.median(v) for s,v in data[k].items()}; b=min(med,key=med.get)
    nb=uniq_nb(b,*k); un=[s for s in nb if s not in med]
    if un: print("  ",k,list(b),f"{len(un)}/{len(nb)} unmeasured", "raw list len",len(s2_lists.neighbours(b)))
print("4) other local minima (unique nb, >=3 measured, all slower)")
lm=[]
for k in fresh:
    med={s:statistics.median(v) for s,v in data[k].items()}; b=min(med,key=med.get)
    for s,v in med.items():
        if s==b: continue
        mn=[x for x in uniq_nb(s,*k) if x in med]
        if len(mn)>=3 and all(med[x]>v for x in mn): lm.append((round((v/med[b]-1)*100,2),k,s,len(mn)))
for x in sorted(lm,reverse=True): print("  ",x)
print("S1 unverified unique counts")
s1d,_,_=stc.read_s1(L)
for model,pairs in s1d.items():
    for pair,sp in pairs.items():
        allv={tuple(stc.parse_split(s)):list(v) for s,v in sp.items()}
        for s,v in m2.get((model,pair),{}).get("splits",{}).items(): allv.setdefault(s,[]).extend(x/1000 for x in v)
        med={s:statistics.median(v) for s,v in allv.items()}; b=min(med,key=med.get)
        nb=uniq_nb(b,model,pair); un=[s for s in nb if s not in med]
        if un: print("  ",model,pair,list(b),f"{len(un)}/{len(nb)}")
