"""The figure in the README, from results/loadtest.json.

    python3 scripts/plot.py        (after loadtest.py)
"""

import argparse
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
SLOTS = ("1", "4", "16")


def pair(axis, labels, first, second, names, colours, unit):
    """Two bars for each label, with their values written above."""
    for offset, values, name, colour in ((-0.2, first, names[0], colours[0]), (0.2, second, names[1], colours[1])):
        bars = axis.bar([i + offset for i in range(len(labels))], values, 0.4, color=colour, label=name)
        for bar, value in zip(bars, values):
            axis.text(bar.get_x() + bar.get_width() / 2, value, (f"{value:.3f}" if value < 0.1 else f"{value:.2f}" if value < 10 else f"{value:,.0f}") + unit, ha="center", va="bottom", fontsize=8.5)
    axis.set_xticks(range(len(labels)))
    axis.set_xticklabels(labels)
    axis.legend(frameon=False, fontsize=9)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=pathlib.Path, default=ROOT / "results/loadtest.json")
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "docs/overview.png")
    arguments = parser.parse_args()
    r = json.loads(arguments.results.read_text())
    figure, ((capacity, slots), (leaving, overload)) = plt.subplots(2, 2, figsize=(13, 9.2))

    values = [r["capacity"][s]["tokens_per_second"] for s in SLOTS]
    bars = capacity.bar(range(3), values, 0.55, color="#1a73e8")
    for bar, value in zip(bars, values):
        capacity.text(bar.get_x() + bar.get_width() / 2, value, f"{value:,.0f}", ha="center", va="bottom", fontsize=10)
    capacity.set_xticks(range(3))
    capacity.set_xticklabels([f"{s} slot" + ("s" if s != "1" else "") for s in SLOTS])
    capacity.set_ylabel("tokens a second, clients always waiting")
    capacity.set_title("Capacity")

    pair(slots, [f"{s} slot" + ("s" if s != "1" else "") for s in SLOTS], [r["slots"][s]["first_token_mean"] for s in SLOTS],
         [r["slots"][s]["finished_p95"] for s in SLOTS], ("wait for the first token, mean", "time to finish, slowest 5%"), ("#1a73e8", "#f29900"), " s")
    slots.set_yscale("log")
    slots.set_ylabel("seconds")
    slots.set_title(f"The same {r['slots']['requests_per_second']:.0f} requests a second")

    labels = ["cancelled", "kept computing"]
    pair(leaving, ["request cancelled\nwhen the client leaves", "work carried on\nfor nobody"], [r["hang_ups"][k]["tokens_computed"] for k in labels],
         [r["hang_ups"][k]["tokens_received"] for k in labels], ("tokens computed", "tokens anyone received"), ("#d93025", "#188038"), "")
    leaving.set_ylabel("tokens")
    leaving.set_title(f"{100 * r['hang_ups']['share_leaving']:.0f}% of clients leave after five tokens")

    labels = ["line of 16", "endless line"]
    pair(overload, ["waiting line of 16\n(%d refused)" % r["overload"]["line of 16"]["refused"], "endless waiting line\n(none refused)"],
         [r["overload"][k]["first_token_p95"] for k in labels], [r["overload"][k]["finished_p95"] for k in labels],
         ("wait for the first token, slowest 5%", "time to finish, slowest 5%"), ("#1a73e8", "#f29900"), " s")
    overload.set_ylabel("seconds")
    overload.set_title(f"Overload: {r['overload']['requests_per_second']:.0f} requests a second, 1.5 times what 16 slots serve")
    for axis in (capacity, slots, leaving, overload):
        axis.grid(alpha=0.25, axis="y")
        axis.spines[["top", "right"]].set_visible(False)
        low, high = axis.get_ylim()
        axis.set_ylim(low, high * (2.0 if axis.get_yscale() == "log" else 1.12))
    figure.tight_layout()
    arguments.out.parent.mkdir(exist_ok=True)
    figure.savefig(arguments.out, dpi=120, metadata={"Software": None})


if __name__ == "__main__":
    main()
