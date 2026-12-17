#!/usr/bin/env python3
"""Regenerate the infrared and leading-logarithm figures from archived probes."""
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

ROOT = Path(__file__).resolve().parent
NAVY, TEAL, RUST, PURPLE, BLUE = "#10354e", "#00796f", "#b4522c", "#795394", "#367ca3"
PAPER = "#eaf2f4"
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.6, "svg.fonttype": "path",
    "svg.hashsalt": "delta-r-probes", "text.color": NAVY,
    "axes.labelcolor": NAVY, "axes.titleweight": "bold", "axes.titlecolor": NAVY,
    "axes.spines.right": False, "axes.spines.top": False, "axes.edgecolor": "#b2c6ce",
    "xtick.color": "#455f70", "ytick.color": "#455f70", "xtick.major.size": 3,
    "ytick.major.size": 3, "grid.linewidth": .6, "grid.color": "#dce7ea",
    "legend.frameon": False, "legend.fontsize": 7.8, "axes.axisbelow": True,
})


def get(table):
    with (ROOT/"data"/f"first_{table}.csv").open() as f:
        return list(csv.DictReader(f))


def save(fig, name):
    path = ROOT / f"first_{name}.svg"
    fig.savefig(path, metadata={"Date": None})
    path.write_text("".join(s.rstrip() + "\n" for s in path.read_text().splitlines()))
    plt.close(fig)


def infrared():
    records = get("infrared")
    cases = [
        ("2", "II", "u,  II", TEAL, "-"), ("21", "II", "g,  II", RUST, "-"),
        ("2", "FI", "u,  FI", BLUE, "--"), ("21", "FI", "g,  FI", PURPLE, "--"),
        ("4", "II", "c,  II", TEAL, "--"), ("5", "II", "b,  II", RUST, "-"),
        ("6", "FI", "t,  FI", BLUE, "-"), ("6", "FF", "t,  FF", PURPLE, "--")]
    fig, axes = plt.subplots(1, 2, figsize=(6.85, 2.88))
    fig.subplots_adjust(left=.086, right=.976, bottom=.19, top=.74, wspace=.25)
    for j, ax in enumerate(axes):
        for pdg, cc, title, col, stroke in cases[j*4:j*4+4]:
            a = np.array(sorted((float(r["stop"]), float(r["ratio"])) for r in records
                                if (r["pdg"], r["connection"]) == (pdg, cc)))
            assert len(a) >= 300 and np.isfinite(a).all()
            assert (a[a[:, 0] <= .5, 1] == 0).all()
            assert np.min(np.diff(a[:, 1])) >= -1.e-8
            ax.plot(*a.T, color=col, linestyle=stroke, linewidth=1.55, label=title)
        ax.axvspan(0, .5, color="#e9edf1", zorder=0)
        ax.axvspan(.5, 1.01, color="#fcf0dc", zorder=0)
        ax.set(xlabel="Stop scale  q  [GeV]", ylim=(-.008, .335) if j==0 else (-.016, .77),
               xlim=(0, 2.2) if j==0 else (0, 9.0))
        if not j:
            ax.set_ylabel("Single-line table ratio")
            ax.set_xticks([0,.5,1.01,1.5,2], ["0","0.5","1.01","1.5","2"])
            ax.set_yticks([0,.1,.2,.3])
        else:
            ax.set_xticks([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
            ax.set_yticks([0,.2,.4,.6])
        ax.grid(axis="y")
        ax.legend(ncol=2, loc="lower left", bbox_to_anchor=(-.03,1.01,1.06,.18),
                  mode="expand", borderaxespad=0, handlelength=2.1, columnspacing=.6)
        ax.text(0, 1.34, ("Light partons", "Heavy quarks")[j], weight="bold",
                ha="left", va="center", fontsize=10, transform=ax.transAxes)
    save(fig, "lines")


def screen():
    records = get("physical")
    cases = [("dy", "ISR charm", "Drell–Yan  ·  c beam"),
             ("jetq", "massless FSR", "Drell–Yan + jet  ·  final quark")]
    bins = [(1,2), (2,2.5), (2.5,3), (3,5), (5,7), (7,10), (10,20)]
    fig, axes = plt.subplots(1, 2, figsize=(6.85, 2.58), sharey=True)
    fig.subplots_adjust(left=.081, right=.981, bottom=.26, top=.737, wspace=.14)
    for ax, (sample, leg, title) in zip(axes, cases):
        rows = {(float(r["low"]),float(r["high"])):r for r in records
                if (r["region"], r["channel"], r["leg"]) == ("all", sample, leg)}
        for k, color, offset, label in [("lost",RUST,-.18,"Nominal density"),
                                         ("lost2",TEAL,.18,"Twice the density")]:
            x = [i for i,b in enumerate(bins) if b in rows]
            y = [float(rows[bins[i]][k]) for i in x]
            err = [float(rows[bins[i]][k+"_se"]) for i in x]
            ax.bar(np.array(x)+offset,y,width=.35,color=color,yerr=err,
                   error_kw={"elinewidth":.85, "capthick":.75, "capsize":1.7,
                             "ecolor":NAVY}, label=label)
        if sample == "dy":
            ax.axvspan(-.5,.5, color=PAPER)
            ax.text(0, .03, "below floor", fontsize=7.5, ha="center",va="center", rotation=90)
        ax.set_title(title,loc="left", fontsize=9.1, pad=7)
        ax.set_xticks(range(len(bins)),[f"{a:g}–{b:g}" for a,b in bins],
                      rotation=36,ha="right",fontsize=7.6,rotation_mode="anchor")
        ax.set(xlim=(-.5,6.5),ylim=(0,.074),yticks=np.arange(0,.071,.02))
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.grid(axis="y")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2,
               bbox_to_anchor=(.5,1.01))
    fig.text(.52,.026,"Emission scale interval  [GeV]",ha="center")
    save(fig, "screen")


if __name__ == "__main__":
    infrared()
    screen()
