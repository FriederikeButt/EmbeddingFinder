"""Figure style (palette, sizes; 7 pt, pdf.fonttype 42, svg.fonttype none).
No font files are shipped: the family list is Helvetica, Arial, DejaVu Sans."""
COPY_BASE = ["#1f77b4", "#7a4fb8", "#17becf", "#bcbd22"]          # copy colours (no red / green: those mark X̄ / Z̄)
COPY_TINT = ["#aacbe2", "#ccbce4", "#a7e6ed", "#e6e6ab"]          # code-qubit fill: 38 % of the copy colour on white
COPY_DARK = ["#144d75", "#55358a", "#0e7c87", "#6b6c12"]          # "copy k" headings
CODE_EC, CODE_LW = "#1a1a1a", 1.1                                  # code qubits: the only black outlines
FILL0, FILLP = "#dcdcdc", "#fee2c9"                                # |0>, |+>; Bell / GHZ members: split |+> / |0>
XFILL, ZFILL = "#ef8a86", "#86c97f"                                # target X̄ (red), Z̄ (green); on both: split
FRAME_BG, FRAME_EC, FRAME_LW, FRAME_PAD = "#f7f7f7", "#b0b0b0", 1.0, 1.0   # lattice frame (pt line, mm padding)
DIAG_LINE = "#8c8c8c"                                              # lines of the inner-code diagrams
CHK, CHK_A = "#8c8c8c", 0.3                                        # check dots
TXT, MUT, BADGE, SEC = "#0b0b0b", "#898781", "#3d3c39", "#52514e"
GHZ_COL = {"X": "#a65309", "Z": "#5c5b55"}
XCOL, ZCOL = "#d0342c", "#1f77b4"                                  # numbered dots of chosen host checks
FS = 7.0
TITLE_FS = 8.5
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
