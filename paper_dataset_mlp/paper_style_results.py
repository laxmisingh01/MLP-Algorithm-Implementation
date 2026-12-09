"""Fit both paper distributions to the supplied fresh/salty data and draw paper-style outputs."""
from __future__ import annotations
import csv, json, math
from pathlib import Path
import numpy as np
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib import colors
from reportlab.pdfbase.pdfmetrics import stringWidth

ROOT=Path(__file__).resolve().parent
DATA=Path(r"C:\Users\Lakshmi Singh\Downloads\data.afreen\data\generated_data")
W,H=landscape(A4)


def read_samples():
    manifest=json.loads((DATA/"generation_manifest.json").read_text(encoding="utf-8"))
    out=[]
    for meta in manifest["conditions"]:
        p=DATA/meta["csv_file"]
        with p.open(newline="",encoding="utf-8-sig") as f:
            rd=csv.DictReader(f); x=np.fromiter((float(r["I_norm"]) for r in rd),dtype=np.float64)
        out.append({**meta,"x":x})
    return out


def lognorm_cdf_scalar(x: float,mu: float,sigma2: float) -> float:
    if x<=0: return 0.0
    return .5*(1+math.erf((math.log(x)-mu)/math.sqrt(2*sigma2)))


def ln_cdf(x,w,lam,mu,sigma2):
    xa=np.asarray(x,dtype=float)
    return w*(-np.expm1(-np.maximum(xa,0)/lam))+(1-w)*np.fromiter(
        (lognorm_cdf_scalar(float(z),mu,sigma2) for z in xa.ravel()),dtype=float,count=xa.size).reshape(xa.shape)


def ln_pdf(x,w,lam,mu,sigma2):
    xa=np.asarray(x,dtype=float); out=np.zeros_like(xa); good=xa>0; z=np.log(xa[good])
    out[good]=w*np.exp(-xa[good]/lam)/lam+(1-w)*np.exp(-(z-mu)**2/(2*sigma2))/(xa[good]*math.sqrt(2*math.pi*sigma2))
    return out


def em_fit_lognormal(x,starts=10,max_iter=1000):
    x=np.asarray(x,dtype=float); lx=np.log(x); n=len(x)
    qs=np.quantile(x,[.05,.2,.4,.6,.8,.95]); best_ll=-np.inf; best=None; best_iter=0
    init=[(.05,0),(.15,1),(.3,2),(.5,3),(.7,4),(.9,5),(.25,0),(.6,5),(.1,3),(.8,2)]
    for j in range(starts):
        w=float(init[j][0]); lam=float(max(qs[init[j][1]],1e-8))
        mu=float(np.mean(lx)); sigma2=float(max(np.var(lx),1e-8)); old=-np.inf
        for it in range(max_iter):
            le=math.log(max(w,1e-14))-math.log(lam)-x/lam
            lg=math.log1p(-min(w,1-1e-14))-lx-.5*math.log(2*math.pi*sigma2)-(lx-mu)**2/(2*sigma2)
            mix=np.logaddexp(le,lg); re=np.exp(le-mix); rl=1-re
            sw=float(re.sum()); sl=float(rl.sum())
            w=float(np.clip(re.mean(),1e-12,1-1e-12))
            lam=max(float(np.dot(re,x)/max(sw,1e-300)),1e-12)
            mu=float(np.dot(rl,lx)/max(sl,1e-300))
            sigma2=max(float(np.dot(rl,(lx-mu)**2)/max(sl,1e-300)),1e-12)
            le=math.log(w)-math.log(lam)-x/lam
            lg=math.log1p(-w)-lx-.5*math.log(2*math.pi*sigma2)-(lx-mu)**2/(2*sigma2)
            ll=float(np.logaddexp(le,lg).sum())
            if abs(ll-old)<1e-8*(1+abs(ll)): break
            old=ll
        if ll>best_ll: best_ll=ll; best=(w,lam,mu,sigma2); best_iter=it+1
    return np.asarray(best,dtype=float),{"log_likelihood":best_ll,"iterations":best_iter}


def gamma_p(a: float,x: float) -> float:
    """Regularized lower incomplete gamma P(a,x), Numerical Recipes series/CF."""
    if x<=0: return 0.0
    gln=math.lgamma(a); tiny=1e-300; eps=2e-14
    if x<a+1:
        ap=a; term=1/a; total=term
        for _ in range(20000):
            ap+=1; term*=x/ap; total+=term
            if abs(term)<abs(total)*eps: break
        return min(1.,max(0.,total*math.exp(-x+a*math.log(x)-gln)))
    b=x+1-a; c=1/tiny; d=1/max(abs(b),tiny)*(1 if b>=0 else -1); h=d
    for i in range(1,20001):
        an=-i*(i-a); b+=2; d=an*d+b
        if abs(d)<tiny: d=tiny
        c=b+an/c
        if abs(c)<tiny: c=tiny
        d=1/d; delta=d*c; h*=delta
        if abs(delta-1)<eps: break
    q=math.exp(-x+a*math.log(x)-gln)*h
    return min(1.,max(0.,1-q))


def eg_cdf(x,theta):
    w,lam,a,b=map(float,theta); xa=np.asarray(x,dtype=float)
    flat=xa.ravel(); vals=np.fromiter((w*(-math.expm1(-max(float(z),0)/lam))+(1-w)*gamma_p(a,max(float(z),0)/b) for z in flat),dtype=float,count=flat.size)
    return vals.reshape(xa.shape)


def eg_pdf(x,theta):
    w,lam,a,b=map(float,theta); xa=np.asarray(x,dtype=float); out=np.zeros_like(xa); good=xa>0; z=xa[good]
    logg=(a-1)*np.log(z)-z/b-math.lgamma(a)-a*math.log(b)
    out[good]=w*np.exp(-z/lam)/lam+(1-w)*np.exp(np.clip(logg,-745,700))
    return out


def estimate_metrics(x,pdf_cdf,params,bins=100):
    upper=max(3.5,float(x.max())*1.01); edges=np.linspace(0,upper,bins+1); width=edges[1]-edges[0]
    obs,_=np.histogram(x,bins=edges,density=True); fit=np.diff(pdf_cdf(edges,params))/width
    err=obs-fit; mse=float(np.mean(err*err)); r2=float(1-np.dot(err,err)/np.dot(obs-obs.mean(),obs-obs.mean()))
    return mse,r2,upper


def scint_eg(p):
    w,l,a,b=p; return float(2*w*l*l+(1-w)*a*(a+1)*b*b-1)


def scint_ln(p):
    w,l,mu,s2=p; return float(2*w*l*l+(1-w)*math.exp(2*mu+2*s2)-1)


def fmt(x):
    return f"{float(x):.6g}"


def table_pdf(rows,path):
    # Landscape vector table, split by water so the parameter tuples remain readable.
    c=canvas.Canvas(str(path),pagesize=landscape(A4))
    for water in ("salty","fresh"):
        subset=sorted([r for r in rows if r["water_type"]==water],key=lambda r:r["bubble_flow_L_min"])
        c.setFont("Helvetica-Bold",17); c.setFillColor(colors.HexColor("#18324A")); c.drawString(38,H-42,f"{water.title()} water - EG and Exponential-Lognormal fit results")
        c.setFont("Helvetica",7.2); c.setFillColor(colors.HexColor("#333333"))
        c.drawString(38,H-57,"Parameters are maximum-likelihood EM estimates. MSE and R-squared use the same 100 density-histogram bins for both models.")
        headers=["BL\nL/min","Measured\nSI","EG\nSI","EG parameters (w, lambda, alpha, beta)","EG MSE","EG R2","ELN\nSI","ELN parameters (w, lambda, mu, sigma2)","ELN MSE","ELN R2"]
        widths=[42,53,53,173,58,53,53,173,58,53]; x0=28; top=H-83; rh=39
        c.setFillColor(colors.HexColor("#17324D")); c.rect(x0,top-rh,sum(widths),rh,fill=1,stroke=0)
        c.setFillColor(colors.white); c.setFont("Helvetica-Bold",7.5)
        cur=x0
        for head,wid in zip(headers,widths):
            for k,line in enumerate(head.split("\n")): c.drawString(cur+3,top-11-k*8,line)
            cur+=wid
        y=top-rh
        for ix,r in enumerate(subset):
            if ix%2==0: c.setFillColor(colors.HexColor("#F0F5F8")); c.rect(x0,y-rh,sum(widths),rh,fill=1,stroke=0)
            c.setStrokeColor(colors.HexColor("#BAC6CF")); c.setLineWidth(.3); c.line(x0,y-rh,x0+sum(widths),y-rh)
            egp=f"({fmt(r['eg_w'])}, {fmt(r['eg_lambda'])}, {fmt(r['eg_alpha'])}, {fmt(r['eg_beta'])})"
            lnp=f"({fmt(r['eln_w'])}, {fmt(r['eln_lambda'])}, {fmt(r['eln_mu'])}, {fmt(r['eln_sigma2'])})"
            vals=[fmt(r['bubble_flow_L_min']),fmt(r['measured_scintillation_index']),fmt(r['eg_scintillation_index']),egp,fmt(r['eg_mse']),fmt(r['eg_r_squared']),fmt(r['eln_scintillation_index']),lnp,fmt(r['eln_mse']),fmt(r['eln_r_squared'])]
            cur=x0; c.setFillColor(colors.black); c.setFont("Helvetica",7.2)
            for val,wid in zip(vals,widths):
                text=str(val)
                if stringWidth(text,"Helvetica",7.2)>wid-5:
                    # Wrap parameter tuples across two lines at comma boundaries.
                    if val.startswith("("):
                        pieces=val[1:-1].split(", "); line1="("+", ".join(pieces[:2])+","; line2=", ".join(pieces[2:])+")"
                        c.drawString(cur+3,y-12,line1); c.drawString(cur+3,y-22,line2)
                    else: c.drawString(cur+3,y-17,text[:int(wid/3)])
                else: c.drawString(cur+3,y-18,text)
                cur+=wid
            y-=rh
        c.setStrokeColor(colors.HexColor("#17324D")); c.line(x0,y,x0+sum(widths),y)
        c.setFont("Helvetica-Oblique",7); c.setFillColor(colors.HexColor("#444444"))
        c.drawString(30,33,"Input files are synthetic bubble-obstruction Monte Carlo traces, not raw observations from the paper. MSE/R2 are protocol-specific to this histogram binning.")
        c.showPage()
    c.save()


def draw_plot_page(c,data,rows,water):
    subset=sorted([d for d in data if d["water_type"]==water and d["bubble_flow_L_min"] in (0.0,2.4,7.1,16.5)],key=lambda d:d["bubble_flow_L_min"])
    rowmap={r["csv_file"]:r for r in rows}
    c.setFont("Helvetica-Bold",17); c.setFillColor(colors.HexColor("#18324A")); c.drawString(38,H-33,f"{water.title()} water: measured samples and fitted PDFs")
    outer_x=48; outer_y=45; gap_x=38; gap_y=34; pw=(W-2*outer_x-gap_x)/2; ph=(H-2*outer_y-52-gap_y)/2
    xlims={0.0:(.92,1.10),2.4:(0,1.2),7.1:(0,1.6),16.5:(0,3.5)}
    for i,d in enumerate(subset):
        r=rowmap[d["csv_file"]]; x=d["x"]; bl=float(d["bubble_flow_L_min"]); xmin,xmax=xlims[bl]
        col=i%2; rr=i//2; ox=outer_x+col*(pw+gap_x); oy=H-outer_y-48-(rr+1)*ph-rr*gap_y
        left=ox+38; bottom=oy+30; cw=pw-48; ch=ph-50
        hist,bins=np.histogram(x,bins=30,range=(xmin,xmax),density=True); centers=(bins[:-1]+bins[1:])/2
        eg=np.asarray([float(r[k]) for k in ("eg_w","eg_lambda","eg_alpha","eg_beta")])
        eln=np.asarray([float(r[k]) for k in ("eln_w","eln_lambda","eln_mu","eln_sigma2")])
        grid=np.linspace(max(xmin,1e-7),xmax,1000); eg_y=eg_pdf(grid,eg); ln_y=ln_pdf(grid,*eln)
        ymax=max(float(hist.max()),float(eg_y.max()),float(ln_y.max()))*1.12
        if ymax<=3: ymax=math.ceil(ymax*2)/2
        elif ymax<=10: ymax=math.ceil(ymax/2)*2
        else: ymax=math.ceil(ymax/5)*5
        # axes and light y-grid
        c.setStrokeColor(colors.HexColor("#222222")); c.setLineWidth(.55); c.line(left,bottom,left+cw,bottom); c.line(left,bottom,left,bottom+ch)
        c.setStrokeColor(colors.HexColor("#D9E0E5")); c.setLineWidth(.3)
        for t in range(1,5):
            yy=bottom+ch*t/4; c.line(left,yy,left+cw,yy)
            c.setFillColor(colors.HexColor("#333333")); c.setFont("Helvetica",6); c.drawRightString(left-4,yy-2,fmt(ymax*t/4))
        def xp(z): return left+(z-xmin)/(xmax-xmin)*cw
        def yp(z): return bottom+min(max(z/ymax,0),1)*ch
        bw=cw*30/(len(centers)*30)*.88
        c.setFillColor(colors.HexColor("#40358C")); c.setStrokeColor(colors.white); c.setLineWidth(.2)
        for z,v in zip(centers,hist):
            bx=xp(z)-bw/2; by=yp(v); c.rect(bx,bottom,bw,max(.1,by-bottom),fill=1,stroke=1)
        for values,colr,dash in ((eg_y,colors.HexColor("#E32636"),None),(ln_y,colors.HexColor("#24B34B"),(3,2))):
            c.setStrokeColor(colr); c.setLineWidth(1.2)
            if dash: c.setDash(dash[0],dash[1])
            else: c.setDash()
            last=None
            for xx,yy in zip(grid,values):
                pt=(xp(xx),yp(yy))
                if last is not None: c.line(last[0],last[1],pt[0],pt[1])
                last=pt
            c.setDash()
        c.setFillColor(colors.HexColor("#222222")); c.setFont("Helvetica-Bold",8); c.drawCentredString(left+cw/2,bottom+ch+9,f"BL={bl:g} L/min")
        c.setFont("Helvetica",6.3)
        for tick in np.linspace(xmin,xmax,5):
            xx=xp(tick); c.setStrokeColor(colors.HexColor("#222222")); c.line(xx,bottom,xx,bottom-3)
            tick_text=f"{tick:.2f}" if xmax-xmin<.3 else f"{tick:.2g}"
            c.drawCentredString(xx,bottom-12,tick_text)
        # compact legend
        lx=left+cw-110; ly=bottom+ch-10
        c.setFillColor(colors.white); c.setStrokeColor(colors.HexColor("#B5B5B5")); c.rect(lx-4,ly-28,112,31,fill=1,stroke=1)
        c.setFillColor(colors.HexColor("#40358C")); c.rect(lx,ly-5,8,6,fill=1,stroke=0); c.setFillColor(colors.black); c.setFont("Helvetica",6.5); c.drawString(lx+13,ly-4,"Measured data")
        c.setStrokeColor(colors.HexColor("#E32636")); c.line(lx,ly-13,lx+9,ly-13); c.drawString(lx+13,ly-15,"Exponential-Gamma")
        c.setStrokeColor(colors.HexColor("#24B34B")); c.setDash(3,2); c.line(lx,ly-23,lx+9,ly-23); c.setDash(); c.drawString(lx+13,ly-25,"Exponential-Lognormal")
        c.setFont("Helvetica",6.2); c.drawCentredString(left+cw/2,oy+3,"Normalized received optical power")
        c.saveState(); c.translate(ox+7,bottom+ch/2); c.rotate(90); c.drawCentredString(0,0,"Probability density function"); c.restoreState()
    c.setFont("Helvetica-Oblique",7); c.setFillColor(colors.HexColor("#444444"))
    c.drawCentredString(W/2,18,"Paper-style model comparison. BL=4.7 L/min is retained in the table; the referenced paper figure omits it.")
    c.showPage()


def run():
    data=read_samples()
    egrows={r["dataset"]:r for r in csv.DictReader((ROOT/"condition_results.csv").open(newline="",encoding="utf-8"))}
    out=[]
    for d in data:
        source=egrows[d["csv_file"]]; x=d["x"]
        eln,info=em_fit_lognormal(x)
        eln_mse,eln_r2,upper=estimate_metrics(x,lambda edges,p:ln_cdf(edges,*p),eln)
        eg=np.asarray([float(source[k]) for k in ("em_w","em_lambda","em_alpha","em_beta")])
        rec={"water_type":d["water_type"],"bubble_flow_L_min":float(d["bubble_flow_L_min"]),"csv_file":d["csv_file"],
             "sample_count":len(x),"measured_scintillation_index":float(x.var()),
             "eg_scintillation_index":scint_eg(eg),"eg_w":eg[0],"eg_lambda":eg[1],"eg_alpha":eg[2],"eg_beta":eg[3],
             "eg_mse":float(source["em_mse"]),"eg_r_squared":float(source["em_r_squared"]),
             "eln_scintillation_index":scint_ln(eln),"eln_w":eln[0],"eln_lambda":eln[1],"eln_mu":eln[2],"eln_sigma2":eln[3],
             "eln_mse":eln_mse,"eln_r_squared":eln_r2,"eln_log_likelihood":info["log_likelihood"],
             "eln_iterations":info["iterations"],"metric_bins":100,"metric_upper":upper}
        out.append(rec)
    fields=list(out[0])
    with (ROOT/"paper_style_fit_table.csv").open("w",newline="",encoding="utf-8") as f:
        wr=csv.DictWriter(f,fieldnames=fields); wr.writeheader(); wr.writerows(out)
    (ROOT/"paper_style_fit_table.json").write_text(json.dumps({"provenance":"synthetic generated data, not paper raw measurements",
        "metric_definition":"100-bin empirical density histogram vs model bin-average density; R2=1-SSE/SST",
        "conditions":out},indent=2),encoding="utf-8")
    md=["# EG and Exponential-Lognormal fit table", "",
        "EG and Exponential-Lognormal parameters were estimated from each supplied dataset with EM. MSE and R-squared compare both fitted densities to the same 100-bin empirical histogram for each condition. The data are synthetic, not the paper's raw measurements.", "",
        "| Water | BL (L/min) | Measured SI | EG SI | EG (w, lambda, alpha, beta) | EG MSE | EG R2 | ELN SI | ELN (w, lambda, mu, sigma2) | ELN MSE | ELN R2 |",
        "|---|---:|---:|---:|---|---:|---:|---:|---|---:|---:|"]
    for r in sorted(out,key=lambda z:(z["water_type"]!="salty",z["bubble_flow_L_min"])):
        egp="("+", ".join(fmt(r[k]) for k in ("eg_w","eg_lambda","eg_alpha","eg_beta"))+")"
        lnp="("+", ".join(fmt(r[k]) for k in ("eln_w","eln_lambda","eln_mu","eln_sigma2"))+")"
        md.append(f"| {r['water_type'].title()} | {r['bubble_flow_L_min']:g} | {fmt(r['measured_scintillation_index'])} | {fmt(r['eg_scintillation_index'])} | {egp} | {fmt(r['eg_mse'])} | {r['eg_r_squared']:.6f} | {fmt(r['eln_scintillation_index'])} | {lnp} | {fmt(r['eln_mse'])} | {r['eln_r_squared']:.6f} |")
    (ROOT/"paper_style_fit_table.md").write_text("\n".join(md)+"\n",encoding="utf-8")
    table_pdf(out,ROOT/"paper_style_fit_table.pdf")
    c=canvas.Canvas(str(ROOT/"paper_style_water_plots.pdf"),pagesize=landscape(A4))
    for water in ("salty","fresh"): draw_plot_page(c,data,out,water)
    c.save()


if __name__=="__main__": run()
