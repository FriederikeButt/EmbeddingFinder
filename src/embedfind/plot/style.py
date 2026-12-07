"""Figure style (palette, sizes; 7 pt, pdf.fonttype 42, svg.fonttype none).  No font files are shipped:
the family list is Helvetica, Arial, DejaVu Sans."""
COPY = [("#2a6fc9", 0.28), ("#2f9a3e", 0.24), ("#7a4fb8", 0.26), ("#c2457a", 0.24)]
COPY_DARK = ["#1d4f93", "#1f6b2b", "#55358a", "#8c2f57"]
PLUS, ZERO = ("#d9822b", 0.22), ("#78786e", 0.22)
BELL = "#fcfcfb"
CHK, TXT, MUT, BADGE, SEC = "#898781", "#0b0b0b", "#898781", "#3d3c39", "#52514e"
GHZ_COL = {"X": "#a65309", "Z": "#5c5b55"}
XCOL, ZCOL = "#d0342c", "#1f77b4"
FS = 7.0
MM = 1 / 25.4
NAME_FS, NUM_FS = 4.6, 3.9

RC = {"font.family": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": FS, "mathtext.fontset": "custom",
      "mathtext.rm": "Helvetica", "mathtext.it": "Helvetica:italic", "mathtext.fallback": "stix", "pdf.fonttype": 42,
      "svg.fonttype": "none", "axes.linewidth": 0.6}


def rc_context():
    import logging

    import matplotlib as mpl
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)   # missing Helvetica -> Arial/DejaVu quietly
    return mpl.rc_context(RC)


_BOLD = None


def bold_family():
    """font family for bold text: Helvetica if a real Helvetica Bold face is installed (matplotlib reads only the
    regular face of macOS's Helvetica.ttc), else Arial (Bold), else DejaVu Sans"""
    global _BOLD
    if _BOLD is None:
        from matplotlib import font_manager as fm
        _BOLD = ["DejaVu Sans"]
        for fam in ("Helvetica", "Arial"):
            f = fm.findfont(fm.FontProperties(family=fam, weight="bold"), fallback_to_default=False)
            if f and "bold" in f.lower():
                _BOLD = [fam, "DejaVu Sans"]
                break
    return _BOLD
