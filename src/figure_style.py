"""Shared vector figure styling and deterministic export."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.text import Text

COLORS = dict(younger="#257D9B", older="#C56A42", ink="#183847", muted="#6A7882", grid="#DFE7EB")
NETWORK_COLORS = {"Vis": "#7B5C8E", "SomMot": "#4395AA", "DorsAttn": "#589C73",
                  "SalVentAttn": "#BF739A", "Limbic": "#C5AC5D", "Cont": "#C27E46", "Default": "#A45158"}


def configure():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.titlesize": 13, "axes.labelsize": 11,
                         "xtick.labelsize": 10, "ytick.labelsize": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": COLORS["muted"], "text.color": COLORS["ink"],
                         "axes.labelcolor": COLORS["ink"], "xtick.color": COLORS["ink"],
                         "ytick.color": COLORS["ink"], "axes.unicode_minus": False,
                         "pdf.fonttype": 42, "ps.fonttype": 42,
                         "savefig.facecolor": "white", "figure.facecolor": "white"})


def export(fig, base):
    base = Path(base)
    base.parent.mkdir(parents=True, exist_ok=True)
    for artist in fig.findobj():
        if hasattr(artist, "get_rasterized") and artist.get_rasterized():
            artist.set_rasterized(False)
    fig.canvas.draw()
    for text in fig.findobj(Text):
        if any(c in text.get_text() for c in [chr(8211), chr(8212)]):
            raise ValueError("Forbidden dash in figure label")
    fig.savefig(base.with_suffix(".pdf"), metadata={"Author": "", "Creator": "Reproducible connectome analysis",
                                                   "CreationDate": None, "ModDate": None})
    fig.savefig(base.with_suffix(".png"), dpi=300)
    plt.close(fig)
