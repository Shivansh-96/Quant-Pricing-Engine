"""Reproduce all CSVs and figures from a fixed synthetic market scenario."""
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from quantpricing import *

OUT=Path(__file__).resolve().parent/"results"
OUT.mkdir(exist_ok=True)
m=Market(100,.03,.01)
p=Heston(.04,2,.04,.3,-.7)
k,t,sigma=100.,1.,.2
plt.style.use("seaborn-v0_8-whitegrid")

def timed(f):
    start=perf_counter()
    ans=f()
    return ans,perf_counter()-start

def save(fig,name):
    fig.tight_layout()
    fig.savefig(OUT/name,dpi=160,bbox_inches="tight")
    plt.close(fig)

def main():
    bs=black_scholes(m,k,t,sigma)
    hf,ft=timed(lambda:heston_fourier(m,p,k,t))
    # Compare only within the same model (Heston vs BS is not pricing error).
    rows=[]
    for n in [2_000,10_000,50_000,200_000]:
        for seed in range(12):
            e,dt=timed(lambda:gbm_mc(m,k,t,sigma,paths=n,seed=seed))
            rows.append(dict(paths=n,seed=seed,price=e.price,stderr=e.stderr,
                             error=e.price-bs,covered=abs(e.price-bs)<=1.96*e.stderr,seconds=dt))
    raw=pd.DataFrame(rows)
    raw.to_csv(OUT/"gbm_trials.csv",index=False)
    summary=raw.groupby("paths").agg(mean_price=("price","mean"),rmse=("error",lambda x:np.sqrt(np.mean(x*x))),
        mean_stderr=("stderr","mean"),coverage=("covered","mean"),median_seconds=("seconds","median")).reset_index()
    summary.to_csv(OUT/"gbm_convergence.csv",index=False)
    fig,ax=plt.subplots(figsize=(8,4.5))
    ax.loglog(summary.paths,summary.rmse,"o-",label="Empirical RMSE (12 seeds)")
    ax.loglog(summary.paths,summary.mean_stderr,"s-",label="Reported standard error")
    ax.loglog(summary.paths,summary.mean_stderr.iloc[0]*np.sqrt(summary.paths.iloc[0]/summary.paths),"--",label="N^-1/2 reference")
    ax.set(xlabel="Number of paths",ylabel="Price error (currency units)",title="GBM Monte Carlo convergence")
    ax.legend();save(fig,"gbm_convergence.png")
    # Multiple independent trials at each time step to separate sampling variation from bias.
    rows=[]
    for steps in [12,52,126,252]:
        for seed in [7,21,42,61]:
            e,dt=timed(lambda:heston_mc(m,p,k,t,paths=40_000,steps=steps,seed=seed))
            rows.append(dict(steps=steps,seed=seed,price=e.price,stderr=e.stderr,error=e.price-hf,seconds=dt))
    h=pd.DataFrame(rows);h.to_csv(OUT/"heston_trials.csv",index=False)
    hs=h.groupby("steps").agg(mean_price=("price","mean"),mean_error=("error","mean"),
        mean_stderr=("stderr","mean"),rmse=("error",lambda x:np.sqrt(np.mean(x*x))),
        median_seconds=("seconds","median")).reset_index()
    hs.to_csv(OUT/"heston_convergence.csv",index=False)
    fig,ax=plt.subplots(figsize=(8,4.5))
    ax.errorbar(hs.steps,hs.mean_price,yerr=1.96*np.sqrt(h.groupby("steps").stderr.apply(lambda x:np.sum(x*x))) / 4,
        marker="o",capsize=4,label="MC mean ± 1.96 pooled SE")
    ax.axhline(hf,ls="--",color="tab:red",label="Fourier reference")
    ax.set(xlabel="Time steps",ylabel="Call price",title="Heston discretization and sampling uncertainty")
    ax.legend();save(fig,"heston_convergence.png")
    # Integration truncation convergence, separately from Monte Carlo.
    rows=[]
    for cutoff in [25,50,100,150,250]:
        value,dt=timed(lambda:heston_fourier(m,p,k,t,cutoff=cutoff))
        rows.append(dict(cutoff=cutoff,price=value,seconds=dt))
    pd.DataFrame(rows).to_csv(OUT/"fourier_cutoff.csv",index=False)
    # Model-generated smile/surface, not calibrated market quotes.
    rows=[]
    for rho in [-.7,0.,.7]:
        scenario=Heston(p.v0,p.kappa,p.theta,p.xi,rho)
        for maturity in [.25,.5,1.,2.]:
            for strike in np.linspace(80,120,17):
                # OTM options avoid loss of numerical precision for ITM prices.
                kind="put" if strike<m.spot*np.exp((m.rate-m.dividend)*maturity) else "call"
                price=heston_fourier(m,scenario,strike,maturity,kind,cutoff=250)
                iv=implied_volatility(m,strike,maturity,price,kind)
                rows.append(dict(rho=rho,maturity=maturity,strike=strike,kind=kind,price=price,iv=iv))
    surface=pd.DataFrame(rows);surface.to_csv(OUT/"implied_volatility.csv",index=False)
    fig,ax=plt.subplots(figsize=(8,4.5))
    for rho,g in surface[surface.maturity==1].groupby("rho"):
        ax.plot(g.strike/m.spot,100*g.iv,marker=".",label=f"rho={rho:+.1f}")
    ax.axhline(20,color="gray",ls=":",label="Black-Scholes input vol")
    ax.set(xlabel="Strike / spot",ylabel="Implied volatility (%)",title="Model-generated Heston smiles at one year")
    ax.legend();save(fig,"smiles.png")
    grid=surface[surface.rho==-.7].pivot(index="maturity",columns="strike",values="iv")
    X,Y=np.meshgrid(grid.columns/m.spot,grid.index)
    fig=plt.figure(figsize=(8,5.5));ax=fig.add_subplot(111,projection="3d")
    plot=ax.plot_surface(X,Y,100*grid.values,cmap="viridis",edgecolor="none")
    ax.set(xlabel="Strike / spot",ylabel="Maturity (years)",zlabel="IV (%)",title="Synthetic Heston implied volatility surface")
    fig.colorbar(plot,ax=ax,shrink=.55,pad=.14,label="IV (%)");save(fig,"iv_surface.png")
    mc,dt=timed(lambda:heston_mc(m,p,k,t,paths=100_000,steps=252,seed=42))
    gm,gt=timed(lambda:gbm_mc(m,k,t,sigma,paths=100_000,seed=42))
    bsv,bt=timed(lambda:black_scholes(m,k,t,sigma))
    benchmark=pd.DataFrame([
        dict(model="GBM",method="Black-Scholes analytical",price=bsv,stderr=0.,seconds=bt,reference=bs),
        dict(model="GBM",method="Monte Carlo",price=gm.price,stderr=gm.stderr,seconds=gt,reference=bs),
        dict(model="Heston",method="Fourier inversion",price=hf,stderr=np.nan,seconds=ft,reference=hf),
        dict(model="Heston",method="Monte Carlo",price=mc.price,stderr=mc.stderr,seconds=dt,reference=hf)])
    benchmark["abs_error"]=abs(benchmark.price-benchmark.reference)
    benchmark.to_csv(OUT/"benchmark.csv",index=False)
    print(benchmark.to_string(index=False));print("\nGBM convergence\n",summary.to_string(index=False));print("\nHeston convergence\n",hs.to_string(index=False))

if __name__=="__main__":
    main()
