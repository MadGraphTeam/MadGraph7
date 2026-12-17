#!/usr/bin/env python3
"""Plot fixed-coupling intercepts and the signed differential closure test."""
from first_infrared import get, save, NAVY, TEAL, RUST, BLUE, np, plt

def draw():
    series = get("weak_resolved")
    fits = get("weak_limits")
    bins = get("weak_shape_bins")
    info = {r["tag"]:r for r in get("weak_inputs")}
    all_cases = [("dy","ll_pt","Drell–Yan"), ("higgs","h_pt","Higgs"),
                 ("top","tt_pt","Top pair"), ("jet","j2_pt","Drell–Yan + jet")]
    cases = [c for c in all_cases if any(f["process"] == c[0] for f in fits)]
    n = len(cases)
    fig, axes = plt.subplots(2, n, figsize=(7.1, 4.04), squeeze=False)
    fig.subplots_adjust(left=.10, right=.986, bottom=.195, top=.818, wspace=.19, hspace=.56)
    for j, (proc, obs, title) in enumerate(cases):
        a, b = axes[:, j]
        a.set_title(title, fontsize=9.4 if n==3 else 8.6, pad=6)
        for ax in (a,b):
            ax.grid(axis="y")
            ax.axhline(1.,color=NAVY,lw=.95,ls=(0,(3,2)))
            ax.tick_params(axis="both", labelsize=7.6)
        for mode, color, mark, shift in [("0",RUST,"s",-.105),("3",TEAL,"o",.105)]:
            def select(row):
                return row["process"]==proc and row["stage"]=="PS" and row["mode"]==mode and row["degree"]=="1"
            matches = [r for r in fits if select(r) and r["cut_GeV"]=="30"]
            if not matches:
                continue
            fit, = matches
            real = float(fit["real_pb"])
            pts = [r for r in series if info[r["tag"]]["process"]==proc and
                   info[r["tag"]]["mode"]==mode and r["stage"]=="PS" and r["var"]==obs and r["pt"]=="30"]
            x = np.array([2.**(-int(r["level"])) for r in pts])
            y = np.array([float(r["coefficient_pb"]) for r in pts])/real
            e = np.array([float(r["coefficient_se_pb"]) for r in pts])/real
            init = float(fit["intercept_pb"])/real
            stop = init+max(x)*float(fit["slope_pb"])/real
            a.plot([0, max(x)], [init, stop], lw=1.1, color=color)
            a.errorbar(x, y, yerr=e, fmt=mark, color=color, ms=3.2, lw=.85, capsize=1.7,
                       label="Δ" if mode=="0" else "Δr")
            a.errorbar(0, init, yerr=float(fit["error_pb"])/real, fmt=mark, mfc="white",
                       mec=color, color=color, ms=3.7, lw=.85, capsize=1.7)
            points = sorted([r for r in bins if select(r) and r["start"]=="30" and float(r["highest"])==max(x)],
                            key=lambda r:float(r["low"]))
            assert len(points)==4
            yy = [float(r["intercept_pb"])/float(r["real_pb"]) for r in points]
            ee = [np.hypot(float(r["se_pb"]),v*float(r["real_se_pb"]))/float(r["real_pb"])
                  for r,v in zip(points,yy)]
            b.errorbar(np.arange(4)+shift, yy, yerr=ee, fmt=mark, color=color, ms=3.6, lw=.85, capsize=2.)
        for k, ax in enumerate((a,b)):
            ax.margins(y=.095)
        a.set(xlim=(-.018,.275), xticks=[0, .0625, .125, .25], xlabel="Coupling fraction  λ")
        a.set_xticklabels(["0","1/16","1/8","1/4"])
        b.set_xticks(range(4), ["30–50", "50–75", "75–100", ">100"],
                     rotation=35, ha="right", rotation_mode="anchor")
        b.set_xlim(-.5,3.5)
    for row in axes:
        low = min(.98,min(a.get_ylim()[0] for a in row))
        high = max(1.02,max(a.get_ylim()[1] for a in row))
        for j,a in enumerate(row):
            a.set_ylim(low,high)
            if j:
                a.tick_params(labelleft=False)
    axes[0,0].set_ylabel("Scaled rate / real")
    axes[1,0].set_ylabel("Intercept / real")
    fig.text(.54,.018,"Resolved interval  [GeV]", ha="center")
    handles, labels = axes[0,0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], ls="--", lw=1, color=NAVY))
    fig.legend(handles, labels+["Independent real coefficient"], ncol=3, loc="upper center",
               bbox_to_anchor=(.54,1.), fontsize=8.3)
    save(fig, "weak")


if __name__ == "__main__":
    draw()
