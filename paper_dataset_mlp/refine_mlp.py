"""Optional MLP-initialized histogram-MSE refinement (not a pure MLP estimate)."""
from __future__ import annotations
import csv, json, math, time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import least_squares
from scipy.special import expit, gammainc
from run_experiment import INPUT, OUT, rows_from_data, fit_metrics


def params_from_z(z):
    w=float(expit(np.clip(z[0],-35,35))); q=float(expit(np.clip(z[1],-35,35)))
    a=float(np.exp(np.clip(z[2],math.log(.08),math.log(1e7))))
    return np.asarray([w,q/w,a,(1-q)/((1-w)*a)])


def z_from_params(p):
    w,lam,a,b=p; q=w*lam
    return np.asarray([math.log(w/(1-w)),math.log(q/(1-q)),math.log(a)])


def cdf(edges,p):
    w,lam,a,b=p
    e=np.asarray(edges)
    return w*(-np.expm1(-e/lam))+(1-w)*gammainc(a,e/b)


def main():
    source=list(csv.DictReader((OUT/"condition_results.csv").open(newline="",encoding="utf-8")))
    by_name={r["dataset"]:r for r in source}
    data=rows_from_data(); rows=[]
    for d in data:
        r=by_name[d["csv_file"]]; x=d["x"]
        bins=int(r["mlp_histogram_bins"] if "mlp_histogram_bins" in r else 100)
        upper=max(3.5,float(x.max())*1.01); edges=np.linspace(0,upper,bins+1); width=edges[1]-edges[0]
        hist,_=np.histogram(x,bins=edges,density=True)
        p0=np.asarray([float(r[f"mlp_{k}"]) for k in ("w","lambda","alpha","beta")])
        def residual(z):
            pp=params_from_z(z)
            return np.diff(cdf(edges,pp))/width-hist
        t=time.perf_counter()
        opt=least_squares(residual,z_from_params(p0),bounds=([-18,-18,math.log(.08)],[18,18,math.log(1e7)]),
                          max_nfev=1500,ftol=1e-12,xtol=1e-12,gtol=1e-12)
        ms=1000*(time.perf_counter()-t); p=params_from_z(opt.x)
        m=fit_metrics(x,p,bins)
        row={"dataset":d["csv_file"],"water_type":d["water_type"],"bubble_flow_L_min":d["bubble_flow_L_min"],
             "refinement":"nonlinear least squares on empirical density bins, initialized by MLP",
             "success":bool(opt.success),"iterations":int(opt.nfev),"refinement_ms":ms}
        for name,v in zip(("w","lambda","alpha","beta"),p): row[name]=float(v)
        row.update(m); row["initial_mlp_mse"]=float(r["mlp_mse"]); row["initial_mlp_r_squared"]=float(r["mlp_r_squared"])
        row["em_mse"]=float(r["em_mse"]); row["em_r_squared"]=float(r["em_r_squared"])
        rows.append(row)
    with (OUT/"refinement_results.csv").open("w",newline="",encoding="utf-8") as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    labels=[f"{r['water_type']}\n{float(r['bubble_flow_L_min']):g}" for r in rows]
    ix=np.arange(len(rows)); width=.25
    fig,axes=plt.subplots(1,2,figsize=(13,4.8))
    for offset,key,label,color in [(-width,"em_mse","EM","#d9544d"),(0,"initial_mlp_mse","MLP only","#4477aa"),(width,"mse","MLP + MSE refinement","#228833")]:
        axes[0].bar(ix+offset,[r[key] for r in rows],width,label=label,color=color)
    axes[0].set_yscale("log"); axes[0].set_ylabel("MSE"); axes[0].set_title("Density histogram MSE (lower is better)"); axes[0].legend(fontsize=8)
    for offset,key,label,color in [(-width,"em_r_squared","EM","#d9544d"),(0,"initial_mlp_r_squared","MLP only","#4477aa"),(width,"r_squared","MLP + MSE refinement","#228833")]:
        axes[1].bar(ix+offset,[r[key] for r in rows],width,label=label,color=color)
    axes[1].set_ylabel("R-squared"); axes[1].set_title("Density histogram R-squared (higher is better)"); axes[1].legend(fontsize=8)
    for ax in axes: ax.set_xticks(ix,labels,rotation=45,ha="right",fontsize=8)
    fig.tight_layout(); fig.savefig(OUT/"three_method_comparison.png",dpi=180); plt.close(fig)
    summary={"method":"MLP initialization followed by direct empirical-histogram MSE minimization; this is a hybrid optimizer, not standalone MLP inference",
             "conditions":len(rows),"lower_mse_than_em":sum(r["mse"]<r["em_mse"] for r in rows),
             "r2_at_least_em":sum(r["r_squared"]>=r["em_r_squared"] for r in rows),
             "mean_mse":float(np.mean([r["mse"] for r in rows])),"mean_r2":float(np.mean([r["r_squared"] for r in rows])),
             "mean_mlp_mse":float(np.mean([r["initial_mlp_mse"] for r in rows])),"mean_em_mse":float(np.mean([r["em_mse"] for r in rows])),
             "mean_mlp_r2":float(np.mean([r["initial_mlp_r_squared"] for r in rows])),"mean_em_r2":float(np.mean([r["em_r_squared"] for r in rows])),
             "results":rows}
    (OUT/"refinement_results.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    mse_gain=100*(1-summary["mean_mse"]/summary["mean_em_mse"])
    r2_gain=summary["mean_r2"]-summary["mean_em_r2"]
    lines=["# MLP versus EM: measured bubble-channel data", "",
      "## Data status", "",
      "The supplied generation manifest identifies the ten 100,000-sample CSVs as synthetic bubble-obstruction Monte Carlo traces calibrated to the paper's scintillation indices. It states that they are not the paper's raw measurements. Results below apply to these supplied synthetic traces.", "",
      "## Methods compared", "",
      "- **EM**: the paper's Exponential-Gamma mixture maximum-likelihood estimator, implemented with eight initializations per file.",
      "- **MLP only**: a feedforward network trained on independently generated, normalized EG samples. It predicts the EG parameters from a 400-bin intensity histogram.",
      "- **MLP + direct MSE refinement**: start from the MLP estimate, then optimize its three latent EG parameters to minimize the empirical density-histogram MSE. This is a hybrid neural initialization plus nonlinear least-squares estimator, not a pure MLP forward pass.", "",
      "## Results", "",
      f"The standalone MLP did not match EM: it had lower MSE in {sum(float(r['initial_mlp_mse'])<float(r['em_mse']) for r in rows)} of 10 conditions and reached at least EM's R-squared in {sum(float(r['initial_mlp_r_squared'])>=float(r['em_r_squared']) for r in rows)} of 10.",
      f"With MLP initialization followed by direct MSE refinement, the fit was better than EM on both metrics in {summary['lower_mse_than_em']} of 10 conditions. Mean MSE was {summary['mean_mse']:.6g} versus {summary['mean_em_mse']:.6g} for EM ({mse_gain:.1f}% lower); mean R-squared was {summary['mean_r2']:.6f} versus {summary['mean_em_r2']:.6f} for EM (difference +{r2_gain:.6f}). Mean refinement time was {np.mean([r['refinement_ms'] for r in rows]):.1f} ms per file, after histogram extraction.",
      "The refinement optimizes the same binned-PDF MSE used for scoring, so a lower MSE and correspondingly higher R-squared are expected. This establishes a useful MLP initialization for a fit-oriented hybrid; it does not show that standalone MLP inference beats EM or that it maximizes likelihood.", "",
      "## Metric protocol", "",
      "For each condition, 100 histogram bins span zero to max(3.5, 1.01 times the observed maximum). Each model density is calculated as probability mass per bin divided by bin width. MSE is the average squared difference between empirical and model bin densities. R-squared is 1 minus residual sum of squares divided by total sum of squares. EM and MLP use identical bins within each condition. The base paper's original bin edges and raw data are unavailable, so its published MSE numbers are not numerically interchangeable with these results.", "",
      "## Artifacts", "",
      "- `condition_results.csv`: per-condition standalone MLP and EM parameters and metrics.",
      "- `refinement_results.csv`: refined MLP initialization parameters and fit metrics.",
      "- `three_method_comparison.png`: MSE and R-squared comparison across all ten conditions.",
      "- `eg_fit_overlay.png`: measured histograms with EM and standalone MLP EG PDFs.",
      "- `metric_comparison.png`: standalone MLP versus EM metrics.",
      "- `mlp_checkpoint.pt`: trained MLP weights and normalization constants.", ""]
    (OUT/"comparison_summary.md").write_text("\n".join(lines),encoding="utf-8")
    print(json.dumps({k:v for k,v in summary.items() if k!="results"},indent=2))


if __name__=="__main__": main()
