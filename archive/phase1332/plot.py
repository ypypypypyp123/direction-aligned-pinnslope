"""Plot missing-trace error ratios and audit the five study arms."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
LABELS = {
    "s0": "Straight\nsynthetic",
    "s1": "Curvature and phase\nsynthetic",
    "s2": "Moveout and wavelet\nmismatch",
    "line03": "USGS Line 03\nprevious field data",
    "line04": "USGS Line 04\nheld-out field data",
}
METHODS = {
    "original": ("Original PINNslope", "#4d4d4d", "o"),
    "direction": ("Direction only", "#0072B2", "s"),
    "direction_prelearn": ("Direction + prelearning", "#CC79A7", "^"),
    "direction_anchor": ("Direction + slope anchor", "#009E73", "D"),
    "version2": ("All three changes (version 2)", "#D55E00", "v"),
}


def main():
    data=json.loads((HERE/"results.json").read_text(encoding="utf-8"))
    with plt.rc_context({"font.family":"DejaVu Sans","font.size":10,"pdf.fonttype":42}):
        fig,ax=plt.subplots(figsize=(10,4.9),layout="constrained")
        indices=np.arange(len(LABELS))
        for i,(method,(label,color,marker)) in enumerate(METHODS.items()):
            vals=[]
            for dataset in LABELS:
                group=data["datasets"][dataset]["pooled"]
                key="nmse" if dataset.startswith("line") else "waveform_nmse"
                vals.append(group[method][key]/group["original"][key])
            ax.scatter(indices+(i-2)*.105,vals,color=color,marker=marker,label=label,zorder=3,s=57)
        ax.axhline(1,color="#666666",linestyle="--",lw=1.1)
        ax.axvline(2.5,color="#b8b8b8",lw=.9)
        ax.set_xlim(-.58,4.58)
        ax.set_ylim(bottom=0)
        ax.set_xticks(indices,labels=LABELS.values())
        ax.set_ylabel("Missing-trace waveform error / original")
        ax.set_title("Which changes improve missing-trace reconstruction?",loc="left",fontweight="bold")
        ax.grid(axis="y",alpha=.26)
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.15),ncol=3,frameon=False,fontsize=8.5)
        ax.spines[["top","right"]].set_visible(False)
        fig.savefig(HERE/"ablation_waveform.pdf")
        fig.savefig(HERE/"ablation_waveform.png",dpi=220)


if __name__=="__main__":
    main()

