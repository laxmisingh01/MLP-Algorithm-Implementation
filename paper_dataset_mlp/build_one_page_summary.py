"""Create a single-page presentation summary of metrics and MLP stages."""
from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A3, landscape
from reportlab.lib import colors
from reportlab.lib.utils import simpleSplit

OUT=Path(__file__).resolve().parent/"mlp_pipeline_and_metrics_one_page.pdf"
W,H=landscape(A3)
NAVY=colors.HexColor("#17324D"); BLUE=colors.HexColor("#4477AA")
ORANGE=colors.HexColor("#E69F00"); GREEN=colors.HexColor("#228833")
PALE=colors.HexColor("#F2F6F9"); INK=colors.HexColor("#1E2A33"); MUTED=colors.HexColor("#52616B")


def text(c,s,x,y,font="Helvetica",size=9,color=INK):
    c.setFont(font,size); c.setFillColor(color); c.drawString(x,y,str(s))


def hbar(c,x,y,w,h,value,max_value,color,log=False):
    c.setFillColor(colors.HexColor("#E5EBEF")); c.roundRect(x,y,w,h,h/2,fill=1,stroke=0)
    if log:
        import math
        lo,hi=-4,1
        t=(math.log10(max(value,10**lo))-lo)/(hi-lo)
    else: t=max(0,min(1,value/max_value))
    c.setFillColor(color); c.roundRect(x,y,max(2,w*t),h,h/2,fill=1,stroke=0)


def metric_panel(c,x,y,w,h,title,values,log=False,max_value=1.0):
    c.setFillColor(colors.white); c.setStrokeColor(colors.HexColor("#C9D3DA")); c.roundRect(x,y,w,h,9,fill=1,stroke=1)
    text(c,title,x+16,y+h-24,"Helvetica-Bold",13,NAVY)
    text(c,"Lower is better" if log else "Higher is better",x+16,y+h-39,"Helvetica-Oblique",8,MUTED)
    label_w=118; value_w=86; bar_x=x+label_w; bar_w=w-label_w-value_w-30
    row_y=y+h-66
    for name,val,color in values:
        text(c,name,x+16,row_y+3,"Helvetica-Bold",9,INK)
        hbar(c,bar_x,row_y,bar_w,15,val,max_value,color,log)
        formatted=f"{val:.6g}" if log else f"{val:.6f}"
        c.setFont("Helvetica-Bold",9); c.setFillColor(INK); c.drawRightString(x+w-14,row_y+3,formatted)
        row_y-=35
    if log:
        # log-axis labels along the bar track
        for power in (-4,-3,-2,-1,0,1):
            xx=bar_x+(power+4)/5*bar_w
            c.setStrokeColor(colors.HexColor("#B6C1C9")); c.setLineWidth(.4); c.line(xx,y+17,xx,y+24)
            c.setFont("Helvetica",7); c.setFillColor(MUTED); c.drawCentredString(xx,y+6,f"10^{power}")


def stage_card(c,x,y,w,h,num,title,body):
    c.setFillColor(PALE); c.setStrokeColor(colors.HexColor("#D2DCE3")); c.roundRect(x,y,w,h,8,fill=1,stroke=1)
    c.setFillColor(NAVY); c.circle(x+20,y+h-21,12,fill=1,stroke=0)
    c.setFillColor(colors.white); c.setFont("Helvetica-Bold",9); c.drawCentredString(x+20,y+h-24,str(num))
    text(c,title,x+40,y+h-24,"Helvetica-Bold",9.3,NAVY)
    lines=simpleSplit(body,"Helvetica",8.3,w-24)
    yy=y+h-42
    for line in lines[:3]:
        text(c,line,x+12,yy,"Helvetica",8.3,INK); yy-=11


def main():
    c=canvas.Canvas(str(OUT),pagesize=landscape(A3),pageCompression=1)
    # Header
    text(c,"UWOC: EG model parameter estimation - MLP pipeline and results",36,H-35,"Helvetica-Bold",21,NAVY)
    text(c,"Presentation summary | Fresh/salty bubble traces: 10 synthetic datasets, 100,000 samples each",36,H-54,"Helvetica",10,MUTED)
    # Means from the same 10-condition comparison, calculated in this project.
    em_mse=.012940872749112983; mlp_mse=1.5084516425853987; hybrid_mse=.009982217372083518
    em_r2=.9848058721882659; mlp_r2=.37263354026701834; hybrid_r2=.9879822113784933
    gap=18; panel_w=(W-72-gap)/2; panel_y=H-290; panel_h=214
    metric_panel(c,36,panel_y,panel_w,panel_h,"Mean density-histogram MSE",[
        ("EM baseline",em_mse,BLUE),("Standalone MLP",mlp_mse,ORANGE),("MLP + MSE refinement",hybrid_mse,GREEN)],log=True)
    metric_panel(c,36+panel_w+gap,panel_y,panel_w,panel_h,"Mean density-histogram R-squared",[
        ("EM baseline",em_r2,BLUE),("Standalone MLP",mlp_r2,ORANGE),("MLP + MSE refinement",hybrid_r2,GREEN)],max_value=1)
    # Headline finding and fair-interpretation note
    note_y=panel_y-27
    text(c,"Finding:",36,note_y,"Helvetica-Bold",10,NAVY)
    text(c,"Standalone MLP underperformed EM (0/10 conditions better on either score). The hybrid improved both scores in 10/10,",86,note_y,"Helvetica",9,INK)
    text(c,"but it adds a direct histogram-MSE optimizer after the MLP; this is not a pure MLP result.",86,note_y-13,"Helvetica",9,INK)
    text(c,"MSE axis is logarithmic. Each condition used the same 100 density bins for all methods; lower MSE and higher R-squared are better.",36,note_y-29,"Helvetica-Oblique",8,MUTED)
    # Stages 1-9, 3 columns x 3 rows
    stage_top=note_y-48
    text(c,"MLP PIPELINE - WHAT WAS IMPLEMENTED",36,stage_top,"Helvetica-Bold",12,NAVY)
    cards=[
      (1,"Generate and validate data","Created normalized Exponential-Gamma samples; checked PDF area and sample means."),
      (2,"Extract features and split","Built fixed histograms and summary features; grouped splits by parameter combination to avoid leakage."),
      (3,"Design constrained MLP","Network predicts w, q=w*lambda and alpha; derives lambda and beta to keep mean equal to one."),
      (4,"Train and tune","Trained with Adam; compared parameter and hybrid losses; selected settings and stopping point using validation data."),
      (5,"Test held-out samples","Evaluated parameters, density fit, KS/NLL and runtime on a held-out EG parameter group."),
      (6,"Stress-test robustness","Ran grouped holdout, added-noise and boundary-parameter checks; generalization remained weak."),
      (7,"Make plots and tables","Generated training curves, PDF/histogram overlays, error plots and result summaries."),
      (8,"Prepare method comparison","Built CSV export/comparison interface. Original Stage 8 had no external EM/MoM files; later EM fitting was run separately on the supplied traces."),
      (9,"Document and combine","Wrote methods, results and limitations; assembled the project outputs into a combined PDF."),
    ]
    cols=3; cw=(W-72-2*14)/3; ch=79; row_gap=8
    card_start=stage_top-19
    for idx,(num,title,body) in enumerate(cards):
        row=idx//cols; col=idx%cols
        x=36+col*(cw+14); y=card_start-(row+1)*ch-row*row_gap
        stage_card(c,x,y,cw,ch,num,title,body)
    footer_y=37
    c.setStrokeColor(colors.HexColor("#C8D2D9")); c.line(36,footer_y+35,W-36,footer_y+35)
    text(c,"Training/validation/testing clarification:",36,footer_y+20,"Helvetica-Bold",8.5,NAVY)
    text(c,"The MLP was trained/validated on simulated EG data. The 10 supplied salty/fresh files were evaluated after training; they were not split into their own train/validation/test sets.",218,footer_y+20,"Helvetica",8.5,INK)
    text(c,"Data note: the supplied manifest says these are synthetic bubble-obstruction simulations calibrated to the paper, not the paper's raw measurements.",36,footer_y+6,"Helvetica-Oblique",8,MUTED)
    c.save()
    print(OUT)


if __name__=="__main__": main()
