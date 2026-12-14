"""Analysis of the CORA-on-BRASIER campaign: tables, figures, summary (from saved data only)."""
import json
from pathlib import Path

import numpy as np

LABELS = {"no_op": "Statu quo", "active__plain": "CORA (actif)", "active__audit": "CORA (actif+audit)",
          "uniform__plain": "Uniforme", "uniform__audit": "Uniforme+audit", "rage__plain": "RAGE",
          "sh__plain": "Seq. Halving", "odlinbai__plain": "OD-LinBAI",
          "active__crn": "CORA+CRN (actif)", "uniform__crn": "Uniforme+CRN",
          "active__crnoracle": "CORA+CRN, bruit oracle", "uniform__crnoracle": "Uniforme+CRN, bruit oracle"}
ORDER = list(LABELS)
COLORS = {"no_op": "#888888", "active__plain": "#1f77b4", "active__audit": "#17becf", "uniform__plain": "#ff7f0e",
          "uniform__audit": "#ffbb78", "rage__plain": "#2ca02c", "sh__plain": "#9467bd", "odlinbai__plain": "#8c564b",
          "active__crn": "#d62728", "uniform__crn": "#e377c2", "active__crnoracle": "#7f0000",
          "uniform__crnoracle": "#a0006a"}


def _boot(x, reps=4000, seed=0):
    x = np.asarray(x, float)
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    m = rng.choice(x, (reps, len(x))).mean(1)
    return float(x.mean()), float(np.quantile(m, .025)), float(np.quantile(m, .975))


def summarize(rows):
    out = {}
    for r in rows:
        out.setdefault((r["method"], r["budget"]), []).append(r)
    table = {}
    for (m, b), rs in out.items():
        ok = [r for r in rs if r["status"] == "ok"]
        rec = {"n": len(rs), "infeasible": len(rs) - len(ok)}
        if ok:
            for k in ("regret", "proposal_regret", "gain_over_status_quo"):
                rec[k] = _boot([r[k] for r in ok])
            rec["adoption"] = _boot([r["adopted"] for r in ok])
            rec["harmful"] = _boot([r["harmful_adoption"] for r in ok])
            rec["audit_rejection"] = float(np.mean([r["audit_rejected"] for r in ok]))
            for key in ("rmse_heldout", "rmse_contrast_heldout"):
                rm = [r[key] for r in ok if key in r]
                rec[key] = _boot(rm) if rm else (np.nan,) * 3
        table[(m, b)] = rec
    return table


def truth_figure(d, meta, truth, space_anchors, costs, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    net = truth - costs
    order = np.argsort(-net)
    fig, ax = plt.subplots(figsize=(7.5, 2.8))
    cols = ["#d62728" if k == meta["baseline"] else ("#1f77b4" if k in space_anchors else "#bbbbbb") for k in order]
    ax.bar(range(len(net)), net[order] - net[meta["baseline"]], color=cols)
    ax.axhline(0, color="k", lw=.6)
    ax.set_xlabel("36 organisations admissibles (triées)")
    ax.set_ylabel("gain net vs statu quo")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#d62728", label="statu quo"), Patch(color="#1f77b4", label="ancres CORA (11, mesurées)"),
                       Patch(color="#bbbbbb", label="composées (prédites)")], fontsize=7, loc="lower left")
    ax.set_xticks([])
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def curves(table, scenario, key, ylabel, path, methods=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    budgets = sorted({b for (_, b) in table})
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    for m in methods or ORDER:
        pts = [(b, table[(m, b)][key]) for b in budgets if (m, b) in table and key in table[(m, b)]]
        pts = [(b, v) for b, v in pts if np.isfinite(v[0])]
        if not pts:
            continue
        b, v = zip(*pts)
        v = np.array(v)
        ls = ":" if m.endswith("oracle") else "--" if m.endswith("crn") else "-"
        ax.plot(b, v[:, 0], ls, marker="o", ms=3, color=COLORS[m], label=LABELS[m], lw=1.4)
        ax.fill_between(b, v[:, 1], v[:, 2], color=COLORS[m], alpha=.12)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("budget (épisodes simulés)")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
    return fig


def legend_figure(path, methods=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fig = plt.figure(figsize=(10, .6))
    hs = [Line2D([], [], color=COLORS[m], ls=":" if m.endswith("oracle") else "--" if m.endswith("crn") else "-",
                 marker="o", ms=3, label=LABELS[m])
          for m in methods or ORDER]
    fig.legend(handles=hs, ncol=6, fontsize=7, frameon=False, loc="center")
    fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def latex_table(table, budget, path):
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r"Procédure & Regret & Adoption & Nuisible & Erreur quadratique moyenne (RMSE) des gains, org. non mesurées\\", r"\midrule"]
    for m in ORDER:
        r = table.get((m, budget))
        if not r:
            continue
        if "regret" not in r:
            lines.append(f"{LABELS[m]} & \\multicolumn{{4}}{{c}}{{infaisable à $B={budget}$}}\\\\")
            continue
        f = lambda v, p=2: "--" if not np.isfinite(v[0]) else f"{v[0]:.{p}f} [{v[1]:.{p}f}, {v[2]:.{p}f}]"
        lines.append(f"{LABELS[m]} & {f(r['regret'])} & {100 * r['adoption'][0]:.0f}\\% & "
                     f"{100 * r['harmful'][0]:.0f}\\% & {f(r['rmse_contrast_heldout'])}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    Path(path).write_text("\n".join(lines))


def analyze_all(out_dir):
    out_dir = Path(out_dir)
    summary = {}
    for d in sorted(p for p in out_dir.iterdir() if (p / "decisions.jsonl").exists()):
        rows = [json.loads(l) for l in (d / "decisions.jsonl").read_text().splitlines()]
        table = summarize(rows)
        meta = json.loads((d / "bank_truth.json").read_text())
        truth_bank = np.load(d / "bank_truth.npz")
        truth = truth_bank["return"].mean(1)
        cal = np.load(d / "bank_calibration.npz")["return"]
        from brasier import cora_bridge as B
        p = B.build(B.SCENARIOS[meta["scenario"]])
        costs = p.public.costs
        fig = d / "figures"
        fig.mkdir(exist_ok=True)
        truth_figure(d, meta, truth, list(p.space.anchors), costs, fig / "truth_values.pdf")
        curves(table, d.name, "regret", "regret (valeur perdue)", fig / "regret.pdf")
        curves(table, d.name, "adoption", "taux d'adoption", fig / "adoption.pdf")
        curves(table, d.name, "proposal_regret", "regret de la proposition", fig / "proposal_regret.pdf")
        curves(table, d.name, "rmse_contrast_heldout", "erreur de prédiction (contrastes)", fig / "rmse_contrast.pdf",
               methods=[m for m in ORDER if m not in ("no_op", "sh__plain")])
        curves(table, d.name, "rmse_heldout", "erreur de prédiction", fig / "rmse.pdf",
               methods=[m for m in ORDER if m not in ("no_op", "sh__plain")])
        legend_figure(fig / "legend.pdf")
        for b in sorted({b for (_, b) in table}):
            latex_table(table, b, fig / f"table_B{b}.tex")
        add = B.additivity(p, truth)
        net = truth - costs
        best = int(np.argmax(net))
        hl = truth_bank["houses_lost"].mean(1)
        se = truth_bank["return"].std(1, ddof=1) / np.sqrt(truth_bank["return"].shape[1])
        summary[d.name] = {
            "scenario": meta, "additivity": add,
            "truth_se_mean": float(se.mean()),
            "sigma_episode": float(np.sqrt(np.mean(cal.var(1, ddof=1)))),
            "sigma_pair": float(np.sqrt(np.mean(np.delete((cal - cal[meta["baseline"]]).var(1, ddof=1), meta["baseline"])))),
            "sigma_episode_truth": float(np.sqrt(np.mean(truth_bank["return"].var(1, ddof=1)))),
            "sigma_pair_truth": float(np.sqrt(np.mean(np.delete((truth_bank["return"] - truth_bank["return"][meta["baseline"]]).var(1, ddof=1), meta["baseline"])))),
            "kurtosis_pair_truth": float(np.mean([((x - x.mean()) ** 4).mean() / x.var() ** 2 for i, x in enumerate(truth_bank["return"] - truth_bank["return"][meta["baseline"]]) if i != meta["baseline"]])),
            "status_quo": {"net": float(net[meta["baseline"]]), "houses_lost": float(hl[meta["baseline"]])},
            "best": {"index": best, "assignment": p.catalogue[best].tolist(), "describe": p.spec.describe(p.catalogue[best], p.env),
                     "net_gain": float(net[best] - net[meta["baseline"]]), "houses_lost": float(hl[best])},
            "table": {f"{m}@{b}": v for (m, b), v in table.items()},
        }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    return summary
