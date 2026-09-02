#!/usr/bin/env python3
"""AI-writing audit of paper.tex prose, scored out of 50.

Two layers. The first is the pattern sweep adapted from the humanizer skill
(Wikipedia's "Signs of AI writing"), which reports every hit with its line and
sentence so a flag can be fixed rather than argued with. The second turns the
stop-slop skill's five dimensions into numbers, because a rubric scored by
judgment cannot be checked twice and gives no way to tell a real gain from a
mood. Each dimension therefore rides on a counted quantity, and the mapping from
count to points is written down here rather than decided per run.

The author bans four things this repo's other batteries do not police, namely
colons, semicolons, em dashes and short lazy sentences, so those carry their own
penalties and are reported separately.

Usage: python3 pipeline/humanizer_scan.py
Writes HUMANIZER_FLAGS.md next to paper.tex and prints the score.
"""
import re
import statistics as st
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = (ROOT / "paper.tex").read_text()
_start = RAW.index(r"\begin{document}")
_end = RAW.index(r"\begin{thebibliography}")


def lineno(pos):
    return RAW.count("\n", 0, pos) + 1


def in_prose(pos):
    return _start <= pos < _end


def sentence_at(pos):
    lo = max(_start, RAW.rfind(". ", _start, pos) + 1)
    hi = RAW.find(". ", pos)
    hi = hi + 1 if hi != -1 else min(pos + 200, _end)
    return re.sub(r"\s+", " ", RAW[lo:hi]).strip()[:230]


# Prose span with comments, floats and macros removed, used by every structural
# measure below. Table bodies are data, not writing.
def prose_text():
    p = re.sub(r"(?<!\\)%.*", "", RAW[_start:_end])
    p = re.sub(r"\\begin\{(table|figure|tabular)\}[\s\S]*?\\end\{\1\}", " ", p)
    p = re.sub(r"\\cite[a-z]*\{[^}]*\}", " CITE ", p)
    p = re.sub(r"\$[^$]*\$", " MATH ", p)
    p = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?(\{[^}]*\})?", " ", p)
    return re.sub(r"\s+", " ", p.replace("{", "").replace("}", "")).strip()


# The marker vocabulary is this paper's object of study, so "delve", "intricate"
# and "realm" appear here as DATA. Flagging them as the author's own diction gets
# the paper exactly backwards, which is why battery E carries the same exemption.
import sys  # noqa: E402
sys.path.insert(0, str(ROOT / "pipeline"))
try:
    from estimators import BUILTIN_MARKERS
    MEASURED = set(w.lower() for w in BUILTIN_MARKERS)
except Exception as _e:  # pragma: no cover
    raise SystemExit(f"cannot load the marker vocabulary, so the data exemption "
                     f"would silently vanish and every marker word would read as "
                     f"the author's diction: {_e}")

# A sentence is talking about the measurement when it names the instrument.
DATA_CUES = ("marker", "vocabulary", "word list", "recede", "receding", "frequency",
             "peak-year", "surge", "post-2022", "delve family", "focal", "token")


def is_data_context(sentence, word):
    if word.lower() not in MEASURED:
        return False
    low = sentence.lower()
    return any(cue in low for cue in DATA_CUES)


PROSE = prose_text()
SENTS = [s for s in re.split(r"(?<=[.!?])\s+", PROSE) if len(s.split()) >= 3]
LENS = [len(s.split()) for s in SENTS]
WORDS = len(PROSE.split())

PATTERNS = [
    (1, "Significance / legacy puffery",
     r"\b(stands as|serves as|is a testament|a testament to|pivotal moment|key turning point|"
     r"evolving landscape|indelible mark|deeply rooted|setting the stage|reflects broader|"
     r"symboliz\w+ its|marks (?:a|the) shift|lasting impact)\b"),
    (2, "Notability puffery",
     r"\b(independent coverage|media outlets|leading expert|widely (?:covered|recognized|regarded)|"
     r"has been featured in|garnered attention)\b"),
    (3, "Superficial -ing tail phrases",
     r",\s*(ensuring|reflecting|highlighting|underscoring|showcasing|demonstrating|emphasizing|"
     r"fostering|contributing|encompassing|cultivating|symbolizing|illustrating|signifying|"
     r"exemplifying|solidifying|paving)\b"),
    (4, "Promotional language",
     r"\b(boasts?|vibrant|profound|breathtaking|stunning|renowned|nestled|in the heart of|"
     r"commitment to|world-class|unparalleled|remarkable)\b"),
    (5, "Vague attribution",
     r"\b(industry reports|observers have|experts (?:argue|believe|say|note)|some critics|"
     r"several (?:sources|publications)|it is (?:believed|thought|widely held) that|"
     r"many (?:researchers|scholars) believe)\b"),
    (6, "Challenges / future-prospects frame",
     r"\b(faces? several challenges|Despite these challenges|Future Outlook|Future Prospects|"
     r"Looking (?:ahead|forward))\b"),
    (7, "Overused AI vocabulary",
     r"\b(delv\w+|tapestry|interplay|intricac\w+|intricate|pivotal|crucial|vital|garner\w*|"
     r"foster\w*|leverag\w*|utiliz\w*|showcas\w+|underscor\w+|enhanc\w+|align(?:s|ed|ing)? with|"
     r"enduring|realm|myriad|holistic|paramount|seamless|groundbreaking|cutting-edge|"
     r"state-of-the-art|landscape|unlock\w*|empower\w*|elevat\w+|game-chang\w+|"
     # "harness" is a noun in this repo, naming the verification harness, so the
     # metaphorical verb is matched by its object instead of by the bare stem.
     r"harness(?:es|ing|ed)? the (?:power|potential|strength)|"
     r"synerg\w+|multifaceted|nuanced|facilitat\w+|instrumental in)\b"),
    (8, "Copula avoidance",
     r"\b(serves as|stands as|represents a|marks a|boasts a|features a|offers a|constitutes a|"
     r"functions as a|acts as a|emerges as)\b"),
    (9, "Negative parallelism",
     r"\bnot (?:only|just|merely|simply)\b|\brather than merely\b|"
     r",\s*no (?:guessing|wasted|hedging|exceptions|shortcuts)\b"),
    (10, "Rule-of-three triads",
     r"\b[a-z]{4,}, [a-z]{4,}, and [a-z]{4,}\b"),
    (12, "False ranges",
     r"\bfrom \w+ing to \w+ing\b|\bfrom the \w+ of [^,.]{0,30} to the \w+ of\b"),
    (14, "Em dash or en dash",
     r"---|(?<!-)\u2014|\u2013"),
    (18, "Emoji",
     r"[\U0001F300-\U0001FAFF\u2600-\u27BF\uFE0F]"),
    (19, "Curly quotation marks",
     r"[\u201c\u201d\u2018\u2019]"),
    (20, "Chatbot correspondence artifacts",
     r"\b(I hope this helps|Of course!|Certainly!|let me know|Would you like|Want me to)\b"),
    (23, "Filler phrases",
     r"\b(in order to|due to the fact that|at this point in time|in the event that|"
     r"has the ability to|it is important to note|it is worth noting|needless to say)\b"),
    (24, "Stacked hedging",
     r"\b(could potentially|might possibly|may perhaps|possibly might|arguably could|"
     r"may potentially|might arguably)\b"),
    (25, "Generic positive conclusion",
     r"\b(future looks bright|exciting times|step in the right direction|journey toward|"
     r"bodes well|promising future)\b"),
    (27, "Persuasive authority trope",
     r"\b(the real question|at its core|in reality|what really matters|fundamentally,|"
     r"the heart of the matter|make no mistake)\b"),
    (28, "Signposting announcement",
     r"\b(let'?s dive|let us explore|without further ado|in this section, we will|"
     r"here'?s what you need)\b"),
    (33, "Conversational rhetorical opener",
     r"(?:^|\. )(Honestly|Look|Here'?s the thing|The thing is|Let'?s be honest)[,?]"),
]

# The author's own bans, which the humanizer skill does not cover.
# The appendices are prose the author's bans apply to, and scanning only as far
# as the bibliography hid nine semicolons and five colons in them. Five colons
# survive, each introducing a verbatim prompt or a quoted abstract, which is the
# case the ban leaves open, so they are subtracted by name instead of ignored.
_APP_START = RAW.find(r"\appendix")
_APP_END = RAW.find(r"\end{document}")


def appendix_text():
    if _APP_START < 0:
        return ""
    a = re.sub(r"(?<!\\)%.*", "", RAW[_APP_START:_APP_END])
    a = re.sub(r"\\begin\{(table|figure|tabular)\}[\s\S]*?\\end\{\1\}", " ", a)
    a = re.sub(r"\$[^$]*\$", " MATH ", a)
    a = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?(\{[^}]*\})?", " ", a)
    return re.sub(r"\s+", " ", a.replace("{", "").replace("}", "")).strip()


APPENDIX = appendix_text()
QUOTE_COLONS = len(re.findall(r"(?:copyediting|rewriting|generation|edit|\d{4}\)):", APPENDIX))

AUTHOR_BANS = [
    ("colon in prose", PROSE.count(":") + max(0, APPENDIX.count(":") - QUOTE_COLONS)),
    ("semicolon in prose", PROSE.count(";") + APPENDIX.count(";")),
    ("em or en dash", len(re.findall(r"\u2014|\u2013|---", PROSE + APPENDIX))),
    ("sentence under 8 words", sum(1 for n in LENS if n < 8)),
]


def build_report():
    out = ["# Humanizer audit of paper.tex", ""]
    total_hits, fired = 0, 0
    for pid, name, rx in PATTERNS:
        hits = [m for m in re.finditer(rx, RAW, re.I) if in_prose(m.start())]
        if pid == 7:
            hits = [h for h in hits
                    if not is_data_context(sentence_at(h.start()), h.group(0))]
        if pid == 10:
            # A triad of marker words is a list of data, not a rhetorical triad.
            hits = [h for h in hits if not re.search(r"\d", h.group(0))
                    and not any(w.strip(", ").lower() in MEASURED
                                for w in h.group(0).split())]
        if not hits:
            out.append(f"## [{pid}] {name}\nHITS: 0\n")
            continue
        fired += 1
        total_hits += len(hits)
        out.append(f"## [{pid}] {name}\nHITS: {len(hits)}\n")
        for h in hits:
            out.append(f"- line {lineno(h.start())} | `{h.group(0).strip()}`")
            out.append(f"  - {sentence_at(h.start())}")
        out.append("")

    # Self-reference cycling. Only a change of noun for the same referent counts.
    # Only a determiner that can only mean THIS manuscript counts. A bare
    # "the paper" in this corpus almost always names a document under audit,
    # as in "the paper's title and keywords", and counting it would push the
    # author to rewrite correct prose to satisfy a miscount.
    refs = Counter(m.group(0).lower() for m in re.finditer(
        r"\b(?:this|the present) (?:paper|study|work|manuscript|article|investigation)\b",
        PROSE, re.I))
    variation = max(0, len(refs) - 1)
    out.append(f"## [11] Elegant variation\nDistinct self-reference nouns: {len(refs)}")
    for k, v in refs.most_common():
        out.append(f"- `{k}`: {v}")
    out.append("")

    # Staccato runs. The author bans these outright, so any run is a defect.
    runs, run = [], []
    for s in SENTS:
        if len(s.split()) < 10:
            run.append(s)
        else:
            if len(run) >= 3:
                runs.append(run[:])
            run = []
    if len(run) >= 3:
        runs.append(run)
    out.append(f"## [31] Staccato runs\nHITS: {len(runs)}")
    for r in runs:
        out.append("- " + " / ".join(x[:45] for x in r))
    out.append("")

    out.append("## Author bans")
    for name, n in AUTHOR_BANS:
        out.append(f"- {name}: {n}")
    out.append("")

    cv = st.pstdev(LENS) / st.mean(LENS)
    out.append("## Rhythm")
    out.append(f"- sentences {len(LENS)}, mean {st.mean(LENS):.1f}, sd {st.pstdev(LENS):.1f}, "
               f"CV {cv:.2f}")
    out.append(f"- over 35 words: {100*sum(1 for n in LENS if n > 35)/len(LENS):.1f}%")
    out.append("- human band for CV runs about 0.45 to 0.60, uniform machine prose sits near 0.30")
    out.append("")
    return out, total_hits, fired, variation, len(runs), cv


def score(variation, staccato, cv):
    """Five stop-slop dimensions, each out of 10, each tied to a counted quantity.

    Every threshold is stated so a rerun reproduces the number and a change in
    score can be traced to a change in the text rather than to a mood.
    """
    per_k = 1000.0 / max(WORDS, 1)

    def band(value, edges):
        """10 points below the first edge, dropping 2 per edge crossed."""
        pts = 10
        for e in edges:
            if value > e:
                pts -= 2
        return max(0, pts)

    # Directness: signposting, authority tropes, rhetorical openers, hedging.
    direct_rx = [rx for pid, _, rx in PATTERNS if pid in (24, 27, 28, 33)]
    direct = sum(len([m for m in re.finditer(rx, RAW, re.I) if in_prose(m.start())])
                 for rx in direct_rx)
    d_direct = band(direct * per_k, [0.05, 0.3, 0.8, 1.5, 3.0])

    # Rhythm: the documented human band for sentence-length CV runs 0.45 to 0.60,
    # so anything inside it is human rhythm and scores full marks. Centring the
    # target on the band's midpoint instead, as this did at first, docked prose
    # that was already inside the band and pushed toward lengthening sentences
    # past the point where a reader benefits. Distance is measured from the
    # nearer edge, not from the centre.
    LO, HI = 0.45, 0.60
    outside = 0.0 if LO <= cv <= HI else (LO - cv if cv < LO else cv - HI)
    d_rhythm = band(outside * 100, [0.5, 2, 5, 9, 14])
    d_rhythm = max(0, d_rhythm - 2 * staccato)

    # Trust: filler, vague attribution, generic conclusions, chatbot artifacts.
    trust_rx = [rx for pid, _, rx in PATTERNS if pid in (5, 20, 23, 25)]
    trust = sum(len([m for m in re.finditer(rx, RAW, re.I) if in_prose(m.start())])
                for rx in trust_rx)
    d_trust = band(trust * per_k, [0.05, 0.3, 0.8, 1.5, 3.0])

    # Authenticity: AI vocabulary, puffery, copula avoidance, triads, and the
    # author's banned punctuation, which is the loudest machine tell here.
    auth = 0
    for pid, _, rx in PATTERNS:
        if pid not in (1, 2, 4, 7, 8, 9, 10, 12):
            continue
        ms = [m for m in re.finditer(rx, RAW, re.I) if in_prose(m.start())]
        if pid == 7:
            ms = [m for m in ms if not is_data_context(sentence_at(m.start()), m.group(0))]
        if pid == 10:
            ms = [m for m in ms if not re.search(r"\d", m.group(0))
                  and not any(w.strip(", ").lower() in MEASURED for w in m.group(0).split())]
        auth += len(ms)
    banned = sum(n for _, n in AUTHOR_BANS)
    d_auth = band(auth * per_k + banned * per_k * 2, [0.3, 1.0, 2.0, 4.0, 7.0])
    d_auth = max(0, d_auth - variation)

    # Density: -ing tail phrases and short lazy sentences, both of which pad.
    dens_rx = [rx for pid, _, rx in PATTERNS if pid in (3,)]
    dens = sum(len([m for m in re.finditer(rx, RAW, re.I) if in_prose(m.start())])
               for rx in dens_rx)
    short = sum(1 for n in LENS if n < 8)
    d_dens = band((dens + short) * per_k, [0.05, 0.5, 1.2, 2.5, 5.0])

    dims = {"directness": d_direct, "rhythm": d_rhythm, "trust": d_trust,
            "authenticity": d_auth, "density": d_dens}
    return dims, sum(dims.values())


def main():
    out, total_hits, fired, variation, staccato, cv = build_report()
    dims, total = score(variation, staccato, cv)
    out.append("## Score")
    for k, v in dims.items():
        out.append(f"- {k}: {v}/10")
    out.append(f"- TOTAL: {total}/50")
    out.append(f"- raw pattern hits: {total_hits} across {fired} firing patterns")
    (ROOT / "HUMANIZER_FLAGS.md").write_text("\n".join(out) + "\n")

    print(f"prose words {WORDS}, sentences {len(LENS)}, CV {cv:.2f}")
    for name, n in AUTHOR_BANS:
        print(f"  ban {name}: {n}")
    print(f"  raw pattern hits {total_hits} across {fired} firing patterns, "
          f"staccato runs {staccato}, self-reference nouns {variation + 1}")
    for k, v in dims.items():
        print(f"  {k:13s} {v}/10")
    print(f"SCORE {total}/50")


if __name__ == "__main__":
    main()
