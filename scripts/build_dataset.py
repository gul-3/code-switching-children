import csv
import re
import sys
from collections import Counter
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
OUT = DATA / "all_corpora.csv"

# CHAT reading
BULLET = re.compile(r"\x15[^\x15]*\x15") # media time stamps
PRECODE = re.compile(r"\[- ?([a-z]{3})\]") # utterance language precode, e.g. [- spa]
AT_S = re.compile(r"\S@s(?::[a-z]{3})?(?![a-z])") # word from the other language: word@s

def read_chat(path):
    lines = path.read_text(encoding="utf-8").split("\n")
    current = None
    for i, line in enumerate(lines, start=1):
        if line.startswith("\t") and current is not None:
            current[2] += " " + line.strip()
            continue
        if current is not None:
            yield tuple(current)
            current = None
        m = re.match(r"\*(\w+):\t(.*)", line)
        if m:
            current = [i, m.group(1), m.group(2)]
    if current is not None:
        yield tuple(current)

def header(path):
    # to return @Languages and a {speaker_code: age_string} map for target children
    text = path.read_text(encoding="utf-8")
    langs = re.search(r"^@Languages:\t(.*)$", text, re.M)
    langs = [x.strip() for x in langs.group(1).split(",")] if langs else []
    ages = {}
    for m in re.finditer(r"^@ID:\t([^\n]*)$", text, re.M):
        f = m.group(1).split("|")
        if len(f) > 7 and f[7] == "Target_Child":
            ages[f[2]] = f[3]
    return langs, ages


def age_to_months(age):
    #2;06.15 -> 30 (years*12 + months; days ignored). -> None
    m = re.match(r"(\d+);(\d+)?", age or "")
    if not m:
        return None
    return int(m.group(1)) * 12 + int(m.group(2) or 0)

# cleaning
DROP_WORDS = {"xxx", "yyy", "www"} # unintelligible / untranscribed material
PUNCT_TOKENS = {".", "?", "!", ",", ";", ":", "„", "‡", '"', "“", "”"}

def clean(raw):
    t = BULLET.sub(" ", raw)
    t = re.sub(r"\[[^\]]*\]", " ", t)
    t = t.replace("<", " ").replace(">", " ")
    words = []
    for tok in t.split():
        if tok.startswith("&") or tok.startswith("+") or tok.startswith("0"):
            continue
        if re.fullmatch(r"\(\.*\)", tok) or tok in PUNCT_TOKENS:
            continue
        tok = re.sub(r"@[a-z]+(?::[a-z]+)?", "", tok) # @-codes
        tok = tok.replace("(", "").replace(")", "")
        tok = re.sub(r"[:^ˈˌ≠↑↓]", "", tok) # prosody
        tok = tok.strip(".?!,;\"“”„‡")
        tok = tok.replace("_", " ").replace("+", " ")
        for w in tok.split():
            if w and w.lower() not in DROP_WORDS:
                words.append(w)
    return " ".join(words)

#labelling

def label(raw, session_language):
    codes = PRECODE.findall(raw)
    code = codes[0] if codes else None
    if code == "hun":
        return "mix", "mixed", "precode [- hun]"
    if AT_S.search(raw):
        return "mix", "mixed", "word@s"
    if code and code != session_language:
        return code, "other", f"precode [- {code}] != session {session_language}"
    if code:
        return code, "same", f"precode [- {code}] == session"
    return session_language, "same", "no code -> session language"


#corpora
def hoff():
    root = DATA / "Hoff"
    for path in sorted(root.glob("biling-*/*/*.cha")):
        lang = path.parts[-3].split("-")[1]
        wave = round(float(path.parts[-2]) * 12)
        _, ages = header(path)
        yield path, "hoff", f"hoff_{path.stem}", lang, wave, ages, {"CHI"}, \
            str(path.relative_to(root).with_suffix(""))

def ferfulice():
    root = DATA / "FerFuLice"
    for path in sorted(list(root.glob("eng/*.cha")) + list(root.glob("spa/*.cha"))):
        lang = path.parts[-2]
        _, ages = header(path)
        twin_age = ages.get("CHI") or ages.get("CHI2")   # twins: same age
        if twin_age:
            for code in ("CHI", "CHI2", "SOL"):
                if not ages.get(code):
                    ages[code] = twin_age
        yield path, "ferfulice", None, lang, None, ages, {"CHI", "CHI2", "SOL"}, \
            str(path.relative_to(root).with_suffix(""))

def deuchar():
    root = DATA / "Deuchar"
    for folder, lang in (("Eng", "eng"), ("Span", "spa")):
        for path in sorted((root / folder).glob("*.cha")):
            _, ages = header(path)
            yield path, "deuchar", "deuchar_CHI", lang, None, ages, {"CHI"}, \
                str(path.relative_to(root).with_suffix(""))

def perez():
    root = DATA / "Perez"
    for path in sorted(root.glob("*/*.cha")):
        langs, ages = header(path)
        lang = langs[0] if langs else "spa"
        yield path, "perez", f"perez_{path.parts[-2]}", lang, None, ages, {"CHI"}, \
            str(path.relative_to(root).with_suffix(""))


CORPORA = [hoff, ferfulice, deuchar, perez] 
MAIN_MAX_AGE = 42   # months, main sample = ages up to 3;6 (where the corpora overlap)

def build():
    fields = ["corpus", "child_id", "session_id", "source_line", "session_language",
              "age_months", "age_wave_months", "analysis_age_months", "main_sample",
              "prev_adult_language", "utterance_raw", "clean", "n_tokens",
              "utt_language", "label3", "label_rule"]
    log = Counter()
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for corpus_fn in CORPORA:
            for path, corpus, child_id, lang, wave, ages, kids, sid in corpus_fn():
                prev_adult = "none"          # reset at the start of every file
                for line_no, spk, raw in read_chat(path):
                    if spk not in kids:
                        # any non-target speaker (parent, investigator, sibling)
                        if clean(raw):
                            prev_adult = label(raw, lang)[0]
                        continue
                    log[corpus, "child_utterances"] += 1
                    text = clean(raw)
                    if not text:
                        log[corpus, "dropped_empty_after_cleaning"] += 1
                        continue
                    utt_lang, lab, rule = label(raw, lang)
                    age = age_to_months(ages.get(spk, ""))
                    analysis_age = wave if wave is not None else age  # Hoff: wave
                    main = analysis_age is not None and analysis_age <= MAIN_MAX_AGE
                    w.writerow({
                        "corpus": corpus,
                        "child_id": child_id or f"{corpus}_{spk}",
                        "session_id": f"{corpus}/{sid}",
                        "source_line": line_no,
                        "session_language": lang,
                        "age_months": age if age is not None else "",
                        "age_wave_months": wave if wave is not None else "",
                        "analysis_age_months": analysis_age if analysis_age is not None else "",
                        "main_sample": int(main),
                        "prev_adult_language": prev_adult,
                        "utterance_raw": BULLET.sub("", raw).strip(),
                        "clean": text,
                        "n_tokens": len(text.split()),
                        "utt_language": utt_lang,
                        "label3": lab,
                        "label_rule": rule,
                    })
                    log[corpus, "kept"] += 1
                    log[corpus, lab] += 1
                    log[corpus, "main_sample"] += int(main)
    for k in sorted(log):
        print(k, log[k])
    print("wrote", OUT)


if __name__ == "__main__":
    sys.exit(build())
