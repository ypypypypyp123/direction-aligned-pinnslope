"""Plot the fixed training checkpoints and exact no-training references."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from data import GROUPS,HERE,SNAPSHOTS,save_json,sha

LABELS={
    "original":("Original PINNslope","o","#555555","--"),
    "observed_single":("Observed slope","s","#BC6500","-"),
    "two_directions":("Two-direction correction","D","#0072A8","-"),
    "reversed_counterterm":("Reversed correction","^","#983A49",":"),
    "no_pretrain":("Directional, no prelearning","+","#5F5191","--"),
}
TITLES=("Straight events","Curvature / phase variation","Wavelet / moveout mismatch")


def main():
    score=HERE/"results.json"
    check=json.loads((HERE/"score_audit.json").read_text(encoding="utf-8"))
    assert check["passed"] and check["score_sha256"]==sha(score)
    results=json.loads(score.read_text(encoding="utf-8"))["groups"]
    with plt.rc_context({"font.family":"DejaVu Sans","font.size":9.5,"pdf.fonttype":42,
                         "axes.spines.top":False,"axes.spines.right":False}):
        fig,axes=plt.subplots(2,3,figsize=(10.4,6.2),sharey="row",sharex=True)
        handles=[]
        for col,(group,title) in enumerate(zip(GROUPS,TITLES,strict=True)):
            for row,(metric,caption) in enumerate((("weak_amp_mae","Weak-reflection\namplitude MAE"),
                                                 ("waveform_nmse","Missing-trace waveform\nNMSE"))):
                ax=axes[row,col]
                data=results[group]["pooled"]
                for arm,(label,m,c,ls) in LABELS.items():
                    y=[data[str(s)][arm][metric] for s in SNAPSHOTS]
                    x=SNAPSHOTS
                    line,=ax.plot(x,y,label=label,marker=m,color=c,linestyle=ls,lw=1.6,ms=5.)
                    if col==row==0:
                        handles.append(line)
                for prior,label,color,style in (("direct_prior","Direct weak prior","#127151",(0,(5,2))),
                                                ("dual_dip","Classical dual-dip fit","#354B72",(0,(1,2)))):
                    ax.axhline(data[str(SNAPSHOTS[-1])][prior][metric],color=color,ls=style,lw=1.25)
                    if col==row==0:
                        handles.append(Line2D([0,1],[0,0],color=color,ls=style,label=label,lw=1.25))
                if row==0:
                    ax.set_title(title,loc="left",weight="bold",fontsize=10.2)
                if col==0:
                    ax.set_ylabel(caption)
                if row==1:
                    ax.set_yscale("log",base=10)
                ax.grid(axis="y",lw=.65,color="#D8D8D8")
                ax.set_xticks(SNAPSHOTS)
                ax.set_xlim(680,4110)
        fig.suptitle("Frozen weak-reflection reconstruction on new scenes",x=.105,y=.963,
                     ha="left",fontsize=16.5,weight="bold")
        fig.text(.105,.912,"Same fivefold mask and two seeds. Each column contains 20 new paired synthetic scenes.",
                 fontsize=9.)
        fig.subplots_adjust(left=.105,right=.97,bottom=.23,top=.83,wspace=.17,hspace=.18)
        fig.supxlabel("Total network updates, including prelearning",x=.54,y=.155,fontsize=9.8)
        fig.legend(handles=handles,ncol=4,loc="lower center",bbox_to_anchor=(.54,.043),
                   frameon=False,handlelength=2.45,fontsize=8.35)
        fig.text(.105,.016,"The NMSE axis is logarithmic. Lines connect fixed saved outputs. Dashed horizontal lines are classical references.",
                 fontsize=7.85)
        for ext in ("pdf","png"):
            out=HERE/f"fresh_reconstruction_curves.{ext}"
            fig.savefig(out,dpi=250,facecolor="white")
        plt.close(fig)
    save_json("figure_receipt.json",dict(provisional=True,source_sha256=sha(score),
              all_saved_steps_shown=True,
              pdf_sha256=sha(HERE/"fresh_reconstruction_curves.pdf"),png_sha256=sha(HERE/"fresh_reconstruction_curves.png")))


if __name__=="__main__":
    main()

