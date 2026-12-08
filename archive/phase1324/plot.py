"""Draw the missing-trace waveform curves from the audited phase results."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogFormatterMathtext
from PIL import Image

from data import HERE, SNAPSHOTS, save_json, sha

NEURAL_STYLES = {
    "original": ("Original PINNslope", "#3A3A3A", "o", "-", 1.8),
    "oriented": ("Observed-direction wavelets", "#0072B2", "D", "-", 2.2),
    "isotropic": ("Direction-free wavelets", "#7B4D91", "s", "--", 1.3),
    "shuffled": ("Shuffled directions", "#AB4D00", "^", "-.", 1.3),
}
BASELINE_STYLES = {
    "sparse": ("Same-dictionary sparse fit", "#2E7655", (0,(2,2))),
    "dual_dip": ("Classical dual-dip fit", "#A53359", (0,(6,3))),
}


def main():
    scores = HERE/"results.json"
    audit = json.loads((HERE/"score_audit.json").read_text(encoding="utf-8"))
    assert audit["passed"] and sha(scores)==audit["score_sha256"]
    report = json.loads(scores.read_text(encoding="utf-8"))["groups"]
    maxima = []
    minima = []
    with plt.rc_context({"font.family":"DejaVu Sans","font.size":10,"pdf.fonttype":42,
                         "figure.facecolor":"white","axes.spines.top":False,
                         "axes.spines.right":False,"axes.labelcolor":"#222222","text.color":"#222222",
                         "axes.linewidth":.8}):
        fig, axes = plt.subplots(1,2,figsize=(9.0,4.55),sharey=True)
        legend_handles = []
        for idx, (ax, (key, info)) in enumerate(zip(axes,report.items(),strict=True)):
            for arm,(label,color,marker,ls,width) in NEURAL_STYLES.items():
                values = [r["waveform_nmse"] for r in info["train_curves"][arm]]
                assert len(values)==len(SNAPSHOTS) and min(values)>0
                minima.append(min(values))
                maxima.append(max(values))
                line, = ax.plot(SNAPSHOTS, values, color=color, linestyle=ls, marker=marker,
                                ms=5.5, lw=width, label=label)
                if idx==0:
                    legend_handles.append(line)
            for arm,(label,color,ls) in BASELINE_STYLES.items():
                value = info["pooled"]["3200"][arm]["waveform_nmse"]
                assert value>0
                minima.append(value)
                maxima.append(value)
                ax.axhline(value, color=color, linestyle=ls, linewidth=1.5, label=label)
                if idx==0:
                    legend_handles.append(Line2D([0,1],[0,0],color=color,ls=ls,lw=1.5,label=label))
            ax.set_title("Straight events" if key=="straight" else "Curvature and phase variation",
                         loc="left",fontweight="bold",fontsize=11)
            ax.set_yscale("log",base=10)
            ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10))
            ax.set_xticks((400,800,1600,2400,3200))
            ax.set_xlim(140,3330)
            ax.set_xlabel("Adam updates per panel")
            ax.grid(axis="y",which="major",color="#D8D8D8",linewidth=.7)
            ax.tick_params(axis="both",labelsize=9)
        axes[0].set_ylabel("Missing-trace waveform NMSE (log scale)")
        axes[0].set_ylim(min(minima)*.66,max(maxima)*1.33)
        fig.subplots_adjust(left=.095,right=.97,bottom=.30,top=.84,wspace=.18)
        fig.text(.095,.92,"Fivefold trace interpolation under a shared training budget",
                 weight="bold",fontsize=15)
        fig.legend(handles=legend_handles,loc="lower left",bbox_to_anchor=(.076,.092),ncol=3,
                   columnspacing=1.6,handlelength=2.7,borderaxespad=.4,frameon=False,fontsize=8.6)
        fig.text(.095,.046,"10 paired scenes per panel, two initializations. Lines connect saved "
                 "snapshots. Classical fits are fixed references.",fontsize=8,color="#444444")
        for ext in ("png","pdf"):
            out = HERE/f"waveform_learning_curves.{ext}"
            if out.exists():
                raise FileExistsError(out)
            fig.savefig(out,dpi=300,facecolor="white")
        plt.close(fig)
    png = HERE/"waveform_learning_curves.png"
    pdf = HERE/"waveform_learning_curves.pdf"
    with Image.open(png) as im:
        size, mode, dpi = im.size, im.mode, im.info.get("dpi")
    save_json("figure_receipt.json",dict(source_sha256=sha(scores),png_sha256=sha(png),
              pdf_sha256=sha(pdf),png_pixels=size,mode=mode,dpi=dpi,matplotlib=matplotlib.__version__,
              panel_order=list(report),axis="log10, shared, no zero-valued data",provisional=True))


if __name__ == "__main__":
    main()

