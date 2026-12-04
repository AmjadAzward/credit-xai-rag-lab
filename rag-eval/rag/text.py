import re

STOP = set("""a an the of to in on for and or is are was were be been it its this that these those with as by at from
how what why when which who whom does do did can could should would will i you my me we our your not no if then than
so such into over under about between each per also name give tell explain example mean means""".split())


def stem(w: str) -> str:
    for suf in ("ing", "ed", "s"):
        if w.endswith(suf) and not w.endswith("ss") and len(w) - len(suf) >= 3:
            w = w[: -len(suf)]
            break
    if w.endswith("e") and len(w) > 4:   # resample / resampling -> resampl
        w = w[:-1]
    return w


def tokenize(text: str) -> list:
    toks = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower())
    return [stem(t) for t in toks if t not in STOP]


def sentences(text: str) -> list:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
