"""Compare a supervised EG MLP with the paper's EM maximum-likelihood fit.

The supplied bubble-channel CSVs are synthetic irradiance traces. The MLP is
trained only on newly generated, unit-mean Exponential-Gamma observations; the
ten supplied traces are reserved for final evaluation.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.optimize import brentq
from scipy.special import digamma, gammainc, gammaln, logsumexp, polygamma
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
INPUT = Path(r"C:\Users\Lakshmi Singh\Downloads\data.afreen\data\generated_data")
OUT = Path(__file__).resolve().parent
FEATURE_BINS = 400
FEATURE_MAX = 8.0


def read_manifest() -> dict:
    return json.loads((INPUT / "generation_manifest.json").read_text(encoding="utf-8"))


def rows_from_data() -> list[dict]:
    manifest = read_manifest()
    by_name = {r["csv_file"]: r for r in manifest["conditions"]}
    result = []
    for path in sorted(INPUT.glob("*.csv")):
        meta = by_name[path.name]
        with path.open(newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            if "I_norm" not in (reader.fieldnames or []):
                raise ValueError(f"{path}: expected I_norm column")
            x = np.fromiter((float(row["I_norm"]) for row in reader), dtype=np.float64)
        if len(x) != int(manifest["samples_per_condition"]):
            raise ValueError(f"Unexpected sample count in {path}: {len(x)}")
        if not np.isfinite(x).all() or np.any(x <= 0):
            raise ValueError(f"Nonpositive or nonfinite values in {path}")
        result.append({**meta, "path": path, "x": x})
    if len(result) != 10:
        raise ValueError(f"Expected 10 water/bubble conditions, found {len(result)}")
    return result


def hist_features(batch: np.ndarray) -> np.ndarray:
    """100-bin relative-frequency vector, with x >= 8 in final overflow bin."""
    edges = np.linspace(0.0, FEATURE_MAX, FEATURE_BINS)
    ids = np.searchsorted(edges, batch, side="right")
    ids = np.minimum(ids, FEATURE_BINS - 1)
    n = batch.shape[1]
    rows = np.repeat(np.arange(batch.shape[0]), n)
    counts = np.bincount(rows * FEATURE_BINS + ids.ravel(),
                         minlength=batch.shape[0] * FEATURE_BINS)
    return counts.reshape(batch.shape[0], FEATURE_BINS).astype(np.float32) / n


def draw_parameters(rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
    # Paper-informed unit-mean prior: nearly pure Gamma at zero bubbles;
    # high-shape Gamma at lower/intermediate bubble flows; moderate shapes at strong flow.
    regime = rng.random(n)
    low = regime < 0.18
    intermediate = (regime >= 0.18) & (regime < 0.78)
    strong = regime >= 0.78
    w = np.empty(n); q = np.empty(n); alpha = np.empty(n)
    w[low] = np.exp(rng.uniform(math.log(1e-5), math.log(.025), low.sum()))
    q[low] = rng.uniform(.002, .12, low.sum())
    alpha[low] = np.exp(rng.uniform(math.log(500), math.log(10000), low.sum()))
    w[intermediate] = rng.uniform(.12, .52, intermediate.sum())
    q[intermediate] = rng.uniform(.03, .34, intermediate.sum())
    alpha[intermediate] = np.exp(rng.uniform(math.log(250), math.log(8000), intermediate.sum()))
    w[strong] = rng.uniform(.4, .75, strong.sum())
    q[strong] = rng.uniform(.025, .3, strong.sum())
    alpha[strong] = np.exp(rng.uniform(math.log(2), math.log(12), strong.sum()))
    lam = q / w
    beta = (1.0 - q) / ((1.0 - w) * alpha)
    params = np.column_stack((w, lam, alpha, beta))
    latent = np.column_stack((np.log(w / (1-w)), np.log(q / (1-q)), np.log(alpha)))
    return params.astype(np.float64), latent.astype(np.float32)


def generate_features(n_cases: int, sample_size: int, seed: int,
                      batch_size: int = 64) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    xs, ys, params_all = [], [], []
    for start in range(0, n_cases, batch_size):
        b = min(batch_size, n_cases - start)
        params, latent = draw_parameters(rng, b)
        w, lam, alpha, beta = params.T
        exp_values = rng.exponential(lam[:, None], size=(b, sample_size))
        gamma_values = rng.gamma(alpha[:, None], beta[:, None], size=(b, sample_size))
        select_exp = rng.random((b, sample_size)) < w[:, None]
        samples = np.where(select_exp, exp_values, gamma_values)
        samples *= (1.0 / samples.mean(axis=1))[:, None]  # mirror observed unit-mean normalization
        xs.append(hist_features(samples))
        ys.append(latent)
        params_all.append(params)
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(params_all)


class ParameterNet(nn.Module):
    """Feedforward MLP; outputs logits for w,q and log(alpha)."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(FEATURE_BINS, 256), nn.ReLU(),
                                 nn.Linear(256, 128), nn.ReLU(),
                                 nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_mlp(seed: int, n_train: int, n_val: int, n_samples: int,
              epochs: int, device: torch.device) -> tuple[ParameterNet, dict]:
    rng = np.random.default_rng(seed)
    print(f"Generating {n_train+n_val} labeled EG training/validation histograms (n={n_samples})...", flush=True)
    xtr, ytr, _ = generate_features(n_train, n_samples, seed + 1)
    xva, yva, _ = generate_features(n_val, n_samples, seed + 2)
    xmean, xscale = xtr.mean(axis=0, keepdims=True), xtr.std(axis=0, keepdims=True)
    xscale[xscale < 1e-5] = 1.0
    ymean, yscale = ytr.mean(axis=0, keepdims=True), ytr.std(axis=0, keepdims=True)
    xt = torch.tensor((xtr-xmean)/xscale, dtype=torch.float32, device=device)
    yt = torch.tensor((ytr-ymean)/yscale, dtype=torch.float32, device=device)
    xv = torch.tensor((xva-xmean)/xscale, dtype=torch.float32, device=device)
    yv = torch.tensor((yva-ymean)/yscale, dtype=torch.float32, device=device)
    model = ParameterNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=7e-4, weight_decay=1e-6)
    best, best_state, stale, patience = float("inf"), None, 0, 30
    hist = {"train_mse": [], "validation_mse": []}
    batch = 256
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(n_train, device=device)
        for ids in order.split(batch):
            pred = model(xt[ids])
            loss = torch.mean((pred-yt[ids])**2)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            train_mse = torch.mean((model(xt)-yt)**2).item()
            val_mse = torch.mean((model(xv)-yv)**2).item()
        hist["train_mse"].append(train_mse); hist["validation_mse"].append(val_mse)
        if val_mse < best - 1e-6:
            best, best_state, stale = val_mse, {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}, 0
        else:
            stale += 1
        if (epoch + 1) % 10 == 0:
            print(f"epoch {epoch+1}: train={train_mse:.5g}, validation={val_mse:.5g}", flush=True)
        if stale >= patience:
            break
    model.load_state_dict(best_state); model.eval()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "xmean": xmean, "xscale": xscale,
                "ymean": ymean, "yscale": yscale,
                "feature_bins": FEATURE_BINS, "feature_max": FEATURE_MAX}, OUT / "mlp_checkpoint.pt")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(hist["train_mse"], label="Training"); ax.plot(hist["validation_mse"], label="Validation")
    ax.set(xlabel="Epoch", ylabel="Standardized latent MSE", title="Synthetic EG training history")
    ax.legend(); fig.tight_layout(); fig.savefig(OUT / "training_history.png", dpi=180); plt.close(fig)
    return model, {"epochs_run": len(hist["train_mse"]), "best_validation_mse": best,
                   "training_cases": n_train, "validation_cases": n_val, "sample_size_per_case": n_samples,
                   "parameter_prior": {"paper_informed_regimes": "near-zero w/high alpha; intermediate w/high alpha; higher w/moderate alpha",
                                       "alpha_ranges": {"low_bubble": [500,10000], "intermediate": [250,8000], "strong_bubble": [2,12]},
                                       "histogram_bins": FEATURE_BINS, "histogram_support": [0,FEATURE_MAX]},
                   "latent_target_normalization": {"mean": ymean.tolist(), "scale": yscale.tolist()},
                   "training_curve": hist}


def predict_mlp(model: ParameterNet, x: np.ndarray, info: dict, device: torch.device) -> np.ndarray:
    xmean=np.asarray(info["xmean"]); xscale=np.asarray(info["xscale"])
    ymean=np.asarray(info["ymean"]); yscale=np.asarray(info["yscale"])
    with torch.inference_mode():
        z=model(torch.tensor((x[None,:]-xmean)/xscale,dtype=torch.float32,device=device)).cpu().numpy()[0]
    latent=z*yscale[0]+ymean[0]
    w=1/(1+np.exp(-np.clip(latent[0],-30,30)))
    q=1/(1+np.exp(-np.clip(latent[1],-30,30)))
    alpha=float(np.exp(np.clip(latent[2],math.log(.08),math.log(10000))))
    lam=q/w; beta=(1-q)/((1-w)*alpha)
    return np.asarray([w,lam,alpha,beta],dtype=float)


def _shape_from_weighted_samples(x: np.ndarray, weights: np.ndarray) -> tuple[float,float]:
    sw=float(weights.sum())
    if sw < 1e-10:
        return 1.0, max(float(x.mean()),1e-8)
    mean=float(np.dot(weights,x)/sw)
    s=math.log(max(mean,1e-300))-float(np.dot(weights,np.log(x))/sw)
    if s <= 1e-10:
        alpha=1e7
    else:
        fn=lambda a: math.log(a)-float(digamma(a))-s
        lo,hi=1e-5,1e7
        alpha=float(brentq(fn,lo,hi,xtol=1e-10,maxiter=200))
    return alpha,mean/alpha


def em_fit(x: np.ndarray, starts: int = 8, max_iter: int = 500) -> tuple[np.ndarray,dict]:
    """EM maximum-likelihood fit for the paper's exponential + gamma mixture."""
    xx=np.asarray(x,dtype=np.float64); xx=xx[xx>0]
    logx=np.log(xx); n=len(xx)
    best_ll=-np.inf; best=None; best_iter=0
    qs=np.quantile(xx,[.05,.2,.4,.6,.8,.95])
    for j in range(starts):
        w0=[.03,.12,.3,.55,.8,.95,.2,.7][j%8]
        lam=max(float(qs[j%len(qs)]),1e-5)
        # initialize Gamma component to carry the residual mean
        gamma_mean=max((xx.mean()-w0*lam)/(1-w0),1e-6)
        alpha0=[.3,1.,3.,10.,100.,1000.,.7,5.][j%8]
        beta=gamma_mean/alpha0; w=w0; alpha=alpha0
        ll_old=-np.inf
        for it in range(max_iter):
            le=np.log(max(w,1e-12))-math.log(lam)-xx/lam
            lg=(math.log(max(1-w,1e-12))+(alpha-1)*logx-xx/beta-gammaln(alpha)-alpha*math.log(beta))
            mix=np.logaddexp(le,lg)
            re=np.exp(le-mix); rg=1-re
            w_new=float(np.clip(re.mean(),1e-10,1-1e-10))
            lam_new=float(np.dot(re,xx)/max(re.sum(),1e-300))
            alpha_new,beta_new=_shape_from_weighted_samples(xx,rg)
            if not np.isfinite(alpha_new+beta_new+lam_new): break
            # Evaluate likelihood after M step, and stop when relative change is small.
            w,lam,alpha,beta=w_new,lam_new,alpha_new,beta_new
            le=np.log(w)-math.log(lam)-xx/lam
            lg=math.log1p(-w)+(alpha-1)*logx-xx/beta-gammaln(alpha)-alpha*math.log(beta)
            ll=float(np.sum(np.logaddexp(le,lg)))
            if abs(ll-ll_old) < 1e-8*(1+abs(ll)):
                break
            ll_old=ll
        if ll > best_ll:
            best_ll=ll; best=np.asarray([w,lam,alpha,beta]); best_iter=it+1
    if best is None:
        raise RuntimeError("EM did not converge to a finite estimate")
    # Reparameterization check; sample mean is one, so fitted mixture mean should be close.
    return best,{"log_likelihood":best_ll,"iterations":best_iter,
                 "unit_mean_fit":float(best[0]*best[1]+(1-best[0])*best[2]*best[3])}


def eg_cdf(x: np.ndarray, theta: np.ndarray) -> np.ndarray:
    w,lam,a,b=theta
    return w*(-np.expm1(-np.maximum(x,0)/lam))+(1-w)*gammainc(a,np.maximum(x,0)/b)


def fit_metrics(x: np.ndarray, theta: np.ndarray, bins: int=100) -> dict:
    # Same PDF-vs-measured-histogram MSE and R^2 forms as the paper; bins and
    # support are fixed per record and used identically for EM and MLP.
    upper=max(3.5,float(np.max(x))*1.01)
    edges=np.linspace(0,upper,bins+1); width=edges[1]-edges[0]
    observed,_=np.histogram(x,bins=edges,density=True)
    predicted=np.diff(eg_cdf(edges,theta))/width
    err=observed-predicted
    mse=float(np.mean(err**2))
    r2=float(1-np.sum(err**2)/np.sum((observed-observed.mean())**2))
    return {"mse":mse,"r_squared":r2,"histogram_bins":bins,"histogram_upper":upper}


def run(args: argparse.Namespace) -> dict:
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.set_num_threads(min(8, max(1, torch.get_num_threads())))
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data=rows_from_data()
    model,traininfo=train_mlp(args.seed,args.train_cases,args.validation_cases,args.train_sample_size,args.epochs,device)
    # MLP normalizers are reconstructed from exactly the training arrays via saved values below.
    # training arrays are deterministically regenerated to avoid a fragile side-channel.
    xtr, ytr, _ = generate_features(args.train_cases,args.train_sample_size,args.seed+1)
    traininfo["xmean"]=xtr.mean(axis=0,keepdims=True)
    traininfo["xscale"]=xtr.std(axis=0,keepdims=True); traininfo["xscale"][traininfo["xscale"]<1e-5]=1.0
    # target moments are deterministic and saved by train_mlp as well.
    ck=torch.load(OUT/"mlp_checkpoint.pt",map_location="cpu",weights_only=False)
    traininfo["xmean"]=ck["xmean"]; traininfo["xscale"]=ck["xscale"]
    traininfo["ymean"]=ck["ymean"]; traininfo["yscale"]=ck["yscale"]
    records=[]
    for d in data:
        x=d["x"]
        t=time.perf_counter(); theta_em, eminfo=em_fit(x,args.em_starts); em_ms=(time.perf_counter()-t)*1000
        features=hist_features(x[None,:])[0]
        t=time.perf_counter(); theta_mlp=predict_mlp(model,features,traininfo,device); mlp_ms=(time.perf_counter()-t)*1000
        metrics_em=fit_metrics(x,theta_em,args.metric_bins); metrics_mlp=fit_metrics(x,theta_mlp,args.metric_bins)
        row={"water_type":d["water_type"],"bubble_flow_L_min":d["bubble_flow_L_min"],
             "dataset":d["csv_file"],"sample_count":len(x),
             "measured_mean":float(x.mean()),"measured_variance":float(x.var()),
             "paper_target_scintillation_index":float(d["target_scintillation_index"]),
             "synthetic_scintillation_index":float(x.var()),
             "em_log_likelihood":eminfo["log_likelihood"],"em_iterations":eminfo["iterations"],
             "em_unit_mean":eminfo["unit_mean_fit"],"em_inference_ms":em_ms,
             "mlp_inference_ms":mlp_ms}
        for method,theta,metrics in [("em",theta_em,metrics_em),("mlp",theta_mlp,metrics_mlp)]:
            for name,value in zip(("w","lambda","alpha","beta"),theta): row[f"{method}_{name}"]=float(value)
            for name,value in metrics.items(): row[f"{method}_{name}"]=value
        row["mse_delta_mlp_minus_em"]=metrics_mlp["mse"]-metrics_em["mse"]
        row["r2_delta_mlp_minus_em"]=metrics_mlp["r_squared"]-metrics_em["r_squared"]
        records.append(row)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/"condition_results.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(records[0])); w.writeheader(); w.writerows(records)
    make_plots(data,records)
    for key in ("xmean","xscale","ymean","yscale"): traininfo.pop(key,None)
    summary={"estimator_comparison":"supervised EG MLP vs multi-start EG EM maximum-likelihood estimator",
             "source_manifest":str(INPUT/"generation_manifest.json"),
             "source_data_status":"synthetic bubble-obstruction Monte Carlo; calibrated to paper scintillation indices, not raw paper measurements",
             "sample_count_per_condition":int(read_manifest()["samples_per_condition"]),
             "mlp_training":traininfo,"metric_protocol":{"definition":"density histogram vs EG bin-average PDF; MSE=mean squared bin-density error; R2=1-SSE/SST",
                 "bins":args.metric_bins,"support":"0 to max(3.5, 1.01*observed maximum), separately per condition; identical for EM and MLP",
                 "feature":"100-bin relative-frequency histogram over [0,8), overflow >=8"},
             "aggregate":{"conditions":len(records),"mlp_lower_mse_count":sum(r["mse_delta_mlp_minus_em"]<0 for r in records),
                 "mlp_higher_or_equal_r2_count":sum(r["r2_delta_mlp_minus_em"]>=0 for r in records),
                 "mean_mse_em":float(np.mean([r["em_mse"] for r in records])),
                 "mean_mse_mlp":float(np.mean([r["mlp_mse"] for r in records])),
                 "mean_r2_em":float(np.mean([r["em_r_squared"] for r in records])),
                 "mean_r2_mlp":float(np.mean([r["mlp_r_squared"] for r in records])),
                 "mean_em_runtime_ms":float(np.mean([r["em_inference_ms"] for r in records])),
                 "mean_mlp_runtime_ms":float(np.mean([r["mlp_inference_ms"] for r in records]))},
             "conditions":records}
    (OUT/"results.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    (OUT/"training_config.json").write_text(json.dumps({"seed":args.seed,"train_cases":args.train_cases,
        "validation_cases":args.validation_cases,"train_sample_size":args.train_sample_size,"epochs_max":args.epochs,
        "mlp_architecture":f"{FEATURE_BINS}-256-128-64-3; ReLU hidden layers; Adam; supervised on latent logits (w,q) and log(alpha)",
        "unit_mean_constraint":"q=w*lambda; beta=(1-q)/((1-w)*alpha)","parameter_prior":traininfo["parameter_prior"]},indent=2),encoding="utf-8")
    write_report(summary)
    print(json.dumps(summary["aggregate"],indent=2),flush=True)
    return summary


def make_plots(data: list[dict], records: list[dict]) -> None:
    by_name={r["dataset"]:r for r in records}
    fig,axes=plt.subplots(2,5,figsize=(17,7),sharey=False)
    gridrows=[]
    for i,d in enumerate(sorted(data,key=lambda z:(z["water_type"],z["bubble_flow_L_min"]))):
        r=by_name[d["csv_file"]]; x=d["x"]; ax=axes[i//5,i%5]
        ax.hist(x,bins=30,density=True,color="#3d328e",alpha=.75,label="Measured synthetic samples")
        upper=max(3.5,float(np.max(x))*1.01); grid=np.linspace(max(1e-6,upper/10000),upper,1200)
        for m,c,style in [("em","#e23d28","-"),("mlp","#19a24a","--")]:
            theta=[r[f"{m}_{k}"] for k in ("w","lambda","alpha","beta")]
            pdf=eg_pdf(grid,np.asarray(theta))
            ax.plot(grid,pdf,color=c,linestyle=style,lw=1.8,label=m.upper())
        ax.set_title(f"{d['water_type'].title()}, BL={d['bubble_flow_L_min']:g} L/min",fontsize=9)
        ax.set_xlabel("Normalized received optical power",fontsize=8); ax.set_ylabel("Density",fontsize=8)
        ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT/"eg_fit_overlay.png",dpi=180); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    labels=[f"{r['water_type']}\n{r['bubble_flow_L_min']:g}" for r in records]
    xpos=np.arange(len(records)); width=.38
    axes[0].bar(xpos-width/2,[r["em_mse"] for r in records],width,label="EM")
    axes[0].bar(xpos+width/2,[r["mlp_mse"] for r in records],width,label="MLP")
    axes[0].set_yscale("log"); axes[0].set_title("Histogram PDF MSE (lower is better)"); axes[0].set_ylabel("MSE");
    axes[0].set_xticks(xpos,labels,rotation=45,ha="right",fontsize=8); axes[0].legend()
    axes[1].bar(xpos-width/2,[r["em_r_squared"] for r in records],width,label="EM")
    axes[1].bar(xpos+width/2,[r["mlp_r_squared"] for r in records],width,label="MLP")
    axes[1].set_title("R-squared (higher is better)"); axes[1].set_ylabel("R-squared")
    axes[1].set_xticks(xpos,labels,rotation=45,ha="right",fontsize=8); axes[1].legend()
    fig.tight_layout(); fig.savefig(OUT/"metric_comparison.png",dpi=180); plt.close(fig)


def eg_pdf(x: np.ndarray,theta: np.ndarray) -> np.ndarray:
    w,lam,a,b=theta; xx=np.asarray(x,dtype=float)
    lg=(a-1)*np.log(np.maximum(xx,1e-300))-xx/b-gammaln(a)-a*math.log(b)
    gamma=np.exp(np.clip(lg,-745,700))
    return w*np.exp(-xx/lam)/lam+(1-w)*gamma


def write_report(s: dict) -> None:
    a=s["aggregate"]; lines=["# Bubble-channel EG fitting: MLP vs EM", "",
      "## Scope and data provenance", "",
      "The ten input CSVs each contain 100,000 normalized intensity samples. Their accompanying generation manifest describes them as synthetic bubble-obstruction Monte Carlo data calibrated to the paper's measured scintillation indices; it explicitly says they are not the paper's raw measurements. The MLP training set was generated independently from the unit-mean Exponential-Gamma family, so none of these ten evaluation files was used for training or model selection.", "",
      "## Method", "",
      "Both methods estimate the same normalized Exponential-Gamma mixture: f(I)=w Exp(I;lambda)+(1-w) Gamma(I;alpha,beta), with q=w*lambda and beta=(1-q)/((1-w)*alpha) enforcing mean one. EM maximizes the sample likelihood using multiple starts. The MLP maps a fixed 400-bin histogram to latent logits for w and q and log(alpha); beta and lambda are derived from the mean-one constraint. Its synthetic training prior reflects the paper's near-zero-weight/high-shape and strong-bubble/moderate-shape regimes.", "",
      f"For each file, the MSE and R-squared compare the empirical density histogram with the model's probability averaged over each bin. Both methods use the same {s['metric_protocol']['bins']} bins and same support within that file. MSE is lower-is-better; R-squared is higher-is-better. These values are protocol-specific: the paper does not provide its original bin edges/raw samples, so its tabulated MSE values should not be compared numerically as if computed on identical bins.", "",
      "## Overall comparison", "",
      f"- Conditions with lower MSE for MLP: {a['mlp_lower_mse_count']} of {a['conditions']}",
      f"- Conditions where MLP R-squared is at least EM: {a['mlp_higher_or_equal_r2_count']} of {a['conditions']}",
      f"- Mean MSE: EM {a['mean_mse_em']:.6g}; MLP {a['mean_mse_mlp']:.6g}",
      f"- Mean R-squared: EM {a['mean_r2_em']:.6f}; MLP {a['mean_r2_mlp']:.6f}",
      f"- Mean inference time: EM {a['mean_em_runtime_ms']:.3f} ms; MLP {a['mean_mlp_runtime_ms']:.3f} ms (timing excludes CSV reading and histogram extraction for MLP).", "",
      "## Per-condition estimates and fit metrics", "",
      "See `condition_results.csv` for all four parameters, MSE, R-squared, and runtime per condition. `eg_fit_overlay.png` and `metric_comparison.png` visualize the comparison.", "",
      "## Interpretation limits", "",
      "The EG family is being fitted to synthetic bubble-channel traces; if those traces do not follow an EG mixture, neither method can remove that model mismatch. EM is a likelihood optimizer, whereas the reported MSE/R-squared score density-histogram agreement; therefore an MLP can have a smaller histogram MSE without being a better maximum-likelihood estimator. MLP estimates are point predictions from synthetic EG training, not an experimental validation or proof of better generalization to raw UWOC measurements.", ""]
    (OUT/"report.md").write_text("\n".join(lines),encoding="utf-8")


def main() -> None:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=20261208)
    p.add_argument("--train-cases",type=int,default=6000)
    p.add_argument("--validation-cases",type=int,default=1000)
    p.add_argument("--train-sample-size",type=int,default=30000)
    p.add_argument("--epochs",type=int,default=220)
    p.add_argument("--em-starts",type=int,default=8)
    p.add_argument("--metric-bins",type=int,default=100)
    args=p.parse_args()
    if min(args.train_cases,args.validation_cases,args.train_sample_size,args.epochs,args.metric_bins,args.em_starts)<1:
        p.error("all count and epoch arguments must be positive")
    run(args)


if __name__=="__main__": main()
