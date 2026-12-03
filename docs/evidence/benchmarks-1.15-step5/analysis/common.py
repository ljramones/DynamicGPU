import xml.etree.ElementTree as ET, statistics as st, math, os, glob
def lines(path):
    """system-out lines of a surefire XML, or a plain log."""
    if path.endswith(".xml"):
        root = ET.parse(path).getroot()
        out = []
        for node in root.iter("system-out"):
            out += [l.strip() for l in (node.text or "").splitlines()]
        return out
    return [l.strip() for l in open(path, errors="replace")]
def raw(ls, kind):
    hdr = None
    for l in ls:
        if l.startswith("raw-header|" + kind + "|"): hdr = l.split("|")[2:]
    rows = []
    for l in ls:
        if l.startswith("raw-" + kind + "|"):
            f = l.split("|")[1:]
            rows.append(dict(zip(hdr, f)))
    return rows
def med(x): return st.median(x)
def pct(x, q):
    x = sorted(x); at = q * (len(x) - 1); lo, hi = math.floor(at), math.ceil(at)
    return x[lo] + (x[hi] - x[lo]) * (at - lo)
