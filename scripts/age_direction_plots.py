"""Switch rates by age and session language, per corpus (descriptive, no models).

For every corpus, session language and age bin: the share of child utterances that are
a full switch (`other`) or mixed (`mixed`). In an English session a switch goes into
Spanish; in a Spanish session it goes into English.

- Uses ALL data, including FerFuLice above 3;6 (main_sample == 0), because nothing is trained.
- Age bins: Hoff uses its three waves (30, 36, 42 months). The other corpora use 6-month
  bins on `analysis_age_months` (bin 18 = 18-23 months).
- Bins with fewer than MIN_N utterances are left out of the plots (still in the table).
- Rates pool utterances, so children who talk more weigh more.

Writes results/age_direction/rates_by_age.csv, summary_by_corpus.csv and three figures.
Usage: .venv/bin/python scripts/age_direction_plots.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "age_direction"
OUT.mkdir(parents=True, exist_ok=True)
MIN_N = 100

INK, INK2, GRID, SURFACE = "#1f1f1e", "#5f5e58", "#e4e3de", "#fcfcfb"
COLOR = {"other": "#2a78d6", "mixed": "#eb6834"}          # full switch, mixed
LABEL = {"other": "Full switch (whole utterance)", "mixed": "Mixed (both languages in one utterance)"}
NAME = {"hoff": "Hoff (USA)", "deuchar": "Deuchar (UK)", "perez": "Pérez-Bazán (USA)", "ferfulice": "FerFuLice (Spain)"}
SESSION = {"eng": "English session: switches into Spanish", "spa": "Spanish session: switches into English"}

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.titlesize": 10.5,
    "axes.titleweight": "bold", "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
})

d = pd.read_csv(ROOT / "data" / "all_corpora.csv", keep_default_na=False, dtype=str)
d["age"] = d["analysis_age_months"].astype(int)
d["bin"] = d["age"].where(d["corpus"] == "hoff", (d["age"] // 6) * 6)

g = d.groupby(["corpus", "session_language", "bin"])
rates = g["label3"].value_counts().unstack(fill_value=0)
rates["n"] = rates.sum(axis=1)
rates["children"] = g["child_id"].nunique()
for c in ["other", "mixed"]:
    rates[f"pct_{c}"] = (100 * rates[c] / rates["n"]).round(2)
rates["plotted"] = rates["n"] >= MIN_N
rates = rates.reset_index()
rates.to_csv(OUT / "rates_by_age.csv", index=False)
print(rates.to_string(index=False))

summ = d.groupby(["corpus", "session_language"])["label3"].value_counts().unstack(fill_value=0)
summ["n"] = summ.sum(axis=1)
for c in ["other", "mixed"]:
    summ[f"pct_{c}"] = (100 * summ[c] / summ["n"]).round(2)
summ = summ.reset_index()
summ.to_csv(OUT / "summary_by_corpus.csv", index=False)
print("\n", summ.to_string(index=False))

YMAX = 25

# Hoff waves: how many children are seen at 1, 2 or 3 waves (is the Hoff curve longitudinal?)
h = d[d["corpus"] == "hoff"].groupby("child_id")["bin"].nunique().value_counts().sort_index()
h.rename_axis("waves_per_child").rename("children").to_csv(OUT / "hoff_children_per_wave_count.csv")
print("\nHoff children by number of waves recorded:\n", h.to_string())


def age_label(m):
    return f"{m // 12};{m % 12}"


def panel(ax, corpus, session, show_legend=False):
    r = rates[(rates["corpus"] == corpus) & (rates["session_language"] == session) & rates["plotted"]]
    ax.set_ylim(0, YMAX)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    ax.set_yticks(range(0, YMAX + 1, 5))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    if r.empty:
        ax.text(0.5, 0.5, "No sessions in this language", ha="center", va="center",
                transform=ax.transAxes, color=INK2)
        ax.set_xticks([])
        return
    x = r["bin"] + (0 if corpus == "hoff" else 3)            # plot bin midpoints
    for c in ["other", "mixed"]:
        ax.plot(x, r[f"pct_{c}"], color=COLOR[c], linewidth=2, marker="o", markersize=7,
                markeredgecolor=SURFACE, markeredgewidth=1.5, label=LABEL[c])
    ticks = list(r["bin"]) if corpus == "hoff" else list(r["bin"])
    ax.set_xticks([t + (0 if corpus == "hoff" else 3) for t in ticks])
    ax.set_xticklabels([age_label(t) if corpus == "hoff" else f"{age_label(t)}–{age_label(t + 5)}"
                        for t in ticks], rotation=0 if len(ticks) < 6 else 45,
                       ha="center" if len(ticks) < 6 else "right")
    ax.set_xlim(min(x) - 3, max(x) + 3)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    if show_legend:
        ax.legend(frameon=False, loc="upper right", fontsize=9)


def figure(corpora, fname, title):
    fig, axes = plt.subplots(len(corpora), 2, figsize=(10, 3.1 * len(corpora) + 0.9), squeeze=False)
    for i, corpus in enumerate(corpora):
        for j, session in enumerate(["eng", "spa"]):
            ax = axes[i, j]
            panel(ax, corpus, session, show_legend=(i == 0 and j == 0))
            ax.set_title(f"{NAME[corpus]}\n{SESSION[session]}", loc="left")
            if j == 0:
                ax.set_ylabel("% of child utterances")
        axes[-1, 0].set_xlabel("Child age (years;months)")
        axes[-1, 1].set_xlabel("Child age (years;months)")
    fig.suptitle(title, x=0.01, ha="left", fontsize=12.5, fontweight="bold")
    fig.text(0.01, 0.005, f"Age bins with fewer than {MIN_N} utterances are not shown. "
             "Hoff: three waves; other corpora: 6-month bins. Source: results/age_direction/rates_by_age.csv",
             fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.98))
    fig.savefig(OUT / fname, dpi=200)
    plt.close(fig)


figure(["hoff", "deuchar", "perez"], "fig1_english_speaking_countries.png",
       "Code-switching by age: corpora from English-speaking countries")
figure(["ferfulice"], "fig2_spain_ferfulice.png",
       "Code-switching by age: FerFuLice twins (Spain), ages 1 to 6")

# Figure 3: overall rates per corpus and session (stacked: full switch + mixed)
order = [("hoff", "eng"), ("hoff", "spa"), ("deuchar", "eng"), ("deuchar", "spa"),
         ("perez", "spa"), ("ferfulice", "eng"), ("ferfulice", "spa")]
s = summ.set_index(["corpus", "session_language"]).loc[order].reset_index()
fig, ax = plt.subplots(figsize=(10, 4.6))
xs = range(len(s))
ax.bar(xs, s["pct_other"], width=0.6, color=COLOR["other"], label=LABEL["other"],
       edgecolor=SURFACE, linewidth=2)
ax.bar(xs, s["pct_mixed"], bottom=s["pct_other"], width=0.6, color=COLOR["mixed"],
       label=LABEL["mixed"], edgecolor=SURFACE, linewidth=2)
for x, (o, m) in zip(xs, zip(s["pct_other"], s["pct_mixed"])):
    ax.text(x, o + m + 0.4, f"{o + m:.1f}%", ha="center", color=INK, fontsize=9)
ax.set_xticks(list(xs))
ax.set_xticklabels([f"{NAME[c].split(' (')[0]}\n{'English' if l == 'eng' else 'Spanish'} session\n"
                    f"→ into {'Spanish' if l == 'eng' else 'English'}" for c, l in order], fontsize=8.5)
ax.axvline(4.5, color=INK2, linewidth=1, linestyle=(0, (3, 3)))
ax.text(2, 19.3, "English-speaking countries", ha="center", color=INK2, fontsize=9)
ax.text(5.5, 19.3, "Spain", ha="center", color=INK2, fontsize=9)
ax.set_ylim(0, 20)
ax.set_yticks(range(0, 21, 4))
ax.yaxis.grid(True, color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
for sp in ["top", "right", "left"]:
    ax.spines[sp].set_visible(False)
ax.tick_params(length=0)
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
ax.set_ylabel("% of child utterances")
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, -0.22), ncol=2, fontsize=9)
ax.set_title("Share of child utterances with a switch, by corpus and session language (all ages)",
             loc="left", fontsize=12, pad=12)
fig.tight_layout()
fig.savefig(OUT / "fig3_summary_by_corpus_session.png", dpi=200)
plt.close(fig)
print("\nwrote", OUT)
