"""
features.py — 140+ hand-crafted features for comment toxicity classification.

Extracted from the main notebook for standalone reuse and importability.
Features span 8 semantic domains: lexical, punctuation, capitalisation,
toxicity/sentiment, engagement, identity, temporal, and post-level aggregations.
"""

import re
import numpy as np
import pandas as pd

# ─────────────────────────────────────────────────────────────
# Regex Patterns
# ─────────────────────────────────────────────────────────────

TOXIC_PATTERN = (
    r'\b(stupid|idiot|hate|moron|dumb|crap|liar|pathetic|hell|damn|fool|'
    r'ignorant|racist|sexist|disgusting|terrible|awful|horrible|trash|garbage|'
    r'scum|filth|jerk|loser|suck|worst|evil|nasty|ugly|ridiculous|absurd|fail)\b'
)
NEG_PATTERN = (
    r'\b(no|not|never|nothing|nobody|none|cant|wont|dont|shouldnt|wouldnt|'
    r'hate|bad|wrong|worst|terrible|fail|poor|weak)\b'
)
POS_PATTERN = (
    r'\b(good|great|love|nice|best|excellent|amazing|wonderful|awesome|'
    r'fantastic|perfect|brilliant|happy|glad|thank|thanks|appreciate)\b'
)
POL_PATTERN = (
    r'\b(trump|obama|biden|liberal|conservative|democrat|republican|government|'
    r'election|vote|president|congress|senate|policy|left|right|wing)\b'
)
REL_PATTERN = (
    r'\b(god|jesus|christian|muslim|jewish|church|religion|bible|faith|'
    r'pray|heaven|atheist|islam)\b'
)
THREAT_PATTERN = (
    r'\b(kill|die|death|murder|shoot|gun|bomb|attack|destroy|fire|burn|'
    r'threat|violence|war|fight|weapon)\b'
)


# ─────────────────────────────────────────────────────────────
# Feature List (used by ColumnTransformer / model pipelines)
# ─────────────────────────────────────────────────────────────

NUM_COLS = [
    "clen","wc","awl","uw","ur","sc","asl","clog","wlog","csqrt",
    "ex","qu","ptot","exr","qur","pd",
    "caps","capr","acw","acwr","shout",
    "prof","profr","hprof","you","your","they","them","atk","satk",
    "neg","pos","sdiff","srat","negr","posr","ispos","sext",
    "pol","relw","threat","threatr",
    "up","dn","vt","vr","vd","con","vlog","ulog","dlog","vra","hdn","hup",
    "emoticon_1","emoticon_2","emoticon_3","etot",
    "if_1","if_2","ift","if1l","if2l","if1h","if1vh","if2h","ifr","ifd","ifp",
    "z0","z1","z2","if2c",
    "hm","hr","hrl","hg","dis","tf","fl","mf",
    "fxi1","fxi1h","rxi1","rlxi1","gxi1","l1ind","flz2","hmz2",
    "vs","sh","md","lg","vlg","shz2","vsz2",
    "pxc","txf","fxd","dxf","axd","sxf","txi","txdn",
    "pid","hr2","dow","iswe","isngt",
    "pn","pa_if_1","pa_if_2","pa_tf","i1d","i2d",
]

CAT_COLS = ["race", "religion", "gender"]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add all 140+ numeric features in-place."""
    df = df.copy()
    c   = df["text"]
    raw = df["comment"].fillna("")

    # ── 1. Lexical ────────────────────────────────────────────
    df["clen"]  = c.str.len()
    df["wc"]    = c.str.split().str.len().fillna(0)
    df["awl"]   = df["clen"] / (df["wc"] + 1)
    df["uw"]    = c.apply(lambda x: len(set(str(x).split())))
    df["ur"]    = df["uw"] / (df["wc"] + 1)
    df["sc"]    = c.str.count(r'[.!?]') + 1
    df["asl"]   = df["wc"] / df["sc"]
    df["clog"]  = np.log1p(df["clen"])
    df["wlog"]  = np.log1p(df["wc"])
    df["csqrt"] = np.sqrt(df["clen"])

    # ── 2. Punctuation ────────────────────────────────────────
    df["ex"]   = c.str.count("!")
    df["qu"]   = c.str.count(r"\?")
    df["ptot"] = df["ex"] + df["qu"] + c.str.count(r"\.") + c.str.count(",")
    df["exr"]  = df["ex"]   / (df["wc"] + 1)
    df["qur"]  = df["qu"]   / (df["wc"] + 1)
    df["pd"]   = df["ptot"] / (df["clen"] + 1)

    # ── 3. Capitalisation ─────────────────────────────────────
    df["caps"]  = raw.apply(lambda x: sum(1 for ch in str(x) if ch.isupper()))
    df["capr"]  = df["caps"] / (df["clen"] + 1)
    df["acw"]   = raw.apply(lambda x: sum(1 for w in str(x).split() if w.isupper() and len(w)>1))
    df["acwr"]  = df["acw"] / (df["wc"] + 1)
    df["shout"] = (df["acw"] >= 3).astype(int)

    # ── 4. Toxicity & Sentiment ───────────────────────────────
    df["prof"]    = c.str.count(TOXIC_PATTERN)
    df["profr"]   = df["prof"] / (df["wc"] + 1)
    df["hprof"]   = (df["prof"] > 0).astype(int)
    df["you"]     = c.str.count(r'\byou\b')
    df["your"]    = c.str.count(r'\byour\b')
    df["they"]    = c.str.count(r'\bthey\b')
    df["them"]    = c.str.count(r'\bthem\b')
    df["atk"]     = (df["you"] + df["your"]) * df["prof"]
    df["satk"]    = ((df["you"] >= 2) & (df["prof"] >= 1)).astype(int)
    df["neg"]     = c.str.count(NEG_PATTERN)
    df["pos"]     = c.str.count(POS_PATTERN)
    df["sdiff"]   = df["pos"] - df["neg"]
    df["srat"]    = (df["pos"] + 1) / (df["neg"] + 2)
    df["negr"]    = df["neg"] / (df["wc"] + 1)
    df["posr"]    = df["pos"] / (df["wc"] + 1)
    df["ispos"]   = (df["sdiff"] > 0).astype(int)
    df["sext"]    = ((df["pos"] >= 3) | (df["neg"] >= 3)).astype(int)
    df["pol"]     = c.str.count(POL_PATTERN)
    df["relw"]    = c.str.count(REL_PATTERN)
    df["threat"]  = c.str.count(THREAT_PATTERN)
    df["threatr"] = df["threat"] / (df["wc"] + 1)

    # ── 5. Engagement ─────────────────────────────────────────
    df["up"]  = pd.to_numeric(df["upvote"],   errors="coerce").fillna(0)
    df["dn"]  = pd.to_numeric(df["downvote"], errors="coerce").fillna(0)
    df["vt"]  = df["up"] + df["dn"]
    df["vr"]  = df["up"] / (df["vt"] + 1)
    df["vd"]  = df["up"] - df["dn"]
    df["con"] = ((df["up"] > 0) & (df["dn"] > 0)).astype(int)
    df["vlog"] = np.log1p(df["vt"])
    df["ulog"] = np.log1p(df["up"])
    df["dlog"] = np.log1p(df["dn"])
    df["vra"]  = (df["up"] + 1) / (df["dn"] + 2)
    df["hdn"]  = (df["dn"] >= 5).astype(int)
    df["hup"]  = (df["up"] >= 10).astype(int)

    for col in ["emoticon_1","emoticon_2","emoticon_3","if_1","if_2"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    df["etot"]  = df["emoticon_1"] + df["emoticon_2"] + df["emoticon_3"]
    df["ift"]   = df["if_1"] + df["if_2"]
    df["if1l"]  = np.log1p(df["if_1"])
    df["if2l"]  = np.log1p(df["if_2"])
    df["if1h"]  = (df["if_1"] > 5).astype(int)
    df["if1vh"] = (df["if_1"] > 10).astype(int)
    df["if2h"]  = (df["if_2"] >= 10).astype(int)
    df["ifr"]   = df["if_1"] / (df["if_2"] + 1)
    df["ifd"]   = df["if_1"] - df["if_2"]
    df["ifp"]   = df["if_1"] * df["if_2"]
    df["z0"]    = (df["if_2"] < 5).astype(int)
    df["z1"]    = ((df["if_2"] >= 5) & (df["if_2"] < 10)).astype(int)
    df["z2"]    = (df["if_2"] >= 10).astype(int)
    df["if2c"]  = df["if_2"].clip(0, 30)

    # ── 6. Identity ───────────────────────────────────────────
    df["race"]     = df["race"].fillna("none")
    df["religion"] = df["religion"].fillna("none")
    df["gender"]   = df["gender"].fillna("none")
    df["dis"]  = df["disability"].astype(str).str.lower().map({"true":1,"false":0}).fillna(0)
    df["hr"]   = (df["race"] != "none").astype(int)
    df["hrl"]  = (df["religion"] != "none").astype(int)
    df["hg"]   = (df["gender"] != "none").astype(int)
    df["hm"]   = ((df["hr"]==1)|(df["hrl"]==1)|(df["hg"]==1)).astype(int)
    df["tf"]   = df["hr"] + df["hrl"] + df["hg"] + df["dis"]
    df["fl"]   = (df["tf"] > 0).astype(int)
    df["mf"]   = (df["tf"] >= 2).astype(int)

    # Cross-features
    df["fxi1"]  = df["tf"]  * df["if_1"]
    df["fxi1h"] = df["fl"]  * df["if1h"]
    df["rxi1"]  = df["hr"]  * df["if_1"]
    df["rlxi1"] = df["hrl"] * df["if_1"]
    df["gxi1"]  = df["hg"]  * df["if_1"]
    df["l1ind"] = ((df["fl"]==1) & (df["if_1"]>=5)).astype(int)
    df["flz2"]  = df["fl"] * df["z2"]
    df["hmz2"]  = df["hm"] * df["z2"]
    df["pxc"]   = df["prof"]   * df["capr"]
    df["txf"]   = df["prof"]   * df["tf"]
    df["fxd"]   = df["tf"]     * df["dn"]
    df["dxf"]   = df["dn"]     * df["fl"]
    df["axd"]   = df["atk"]    * df["dn"]
    df["sxf"]   = df["sdiff"]  * df["fl"]
    df["txi"]   = df["threat"] * df["tf"]
    df["txdn"]  = df["threat"] * df["dn"]

    # Length buckets
    df["vs"]   = (df["clen"] < 50).astype(int)
    df["sh"]   = (df["clen"] < 150).astype(int)
    df["md"]   = ((df["clen"]>=150) & (df["clen"]<=400)).astype(int)
    df["lg"]   = (df["clen"] > 400).astype(int)
    df["vlg"]  = (df["clen"] > 700).astype(int)
    df["shz2"] = df["sh"] * df["z2"]
    df["vsz2"] = df["vs"] * df["z2"]

    # ── 7. Temporal ───────────────────────────────────────────
    df["pid"]  = pd.to_numeric(df["post_id"], errors="coerce").fillna(0)
    df["created_date"] = pd.to_datetime(df["created_date"], errors="coerce")
    df["hr2"]   = df["created_date"].dt.hour.fillna(0).astype(int)
    df["dow"]   = df["created_date"].dt.dayofweek.fillna(0).astype(int)
    df["iswe"]  = (df["dow"] >= 5).astype(int)
    df["isngt"] = ((df["hr2"]>=22) | (df["hr2"]<=5)).astype(int)

    return df
