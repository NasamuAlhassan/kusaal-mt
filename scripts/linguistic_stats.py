"""Linguistic counts on the released Kusaal Wikipedia Parallel Corpus.

Counts letters (including look-alike Greek/Cyrillic characters), the glottal
stop, candidate spelling-variant clusters, English words kept in Kusaal text,
numerals, sentence lengths and frequent word forms. These are the counts
reported in the corpus and alignment papers.

Usage: python scripts/linguistic_stats.py corpus/kusaal_wiki_parallel_corpus.csv stats_out.txt
"""
import csv, re, unicodedata, collections, sys, statistics as st
rows=list(csv.DictReader(open(sys.argv[1],encoding='utf-8-sig')))
K=[r['kusaal'] for r in rows]; E=[r['english'] for r in rows]
out=[]
def p(*a): out.append(' '.join(str(x) for x in a))
p("pairs",len(rows))
# characters
cc=collections.Counter(ch for s in K for ch in s)
nonascii={c:n for c,n in cc.items() if ord(c)>127}
p("\n## Non-ASCII characters on Kusaal side (count, name)")
for c,n in sorted(nonascii.items(),key=lambda x:-x[1]):
    p(f"{c!r}\t{n}\t{unicodedata.name(c,'?')}")
comb=sum(n for c,n in cc.items() if unicodedata.combining(c))
p("combining marks total",comb)
letters=sum(n for c,n in cc.items() if c.isalpha())
for c in "ɛɔʋŋƐƆƲŊ'":
    p("share",c,cc[c], f"{100*cc[c]/letters:.2f}% of letters")
# tokens
tok=lambda s: re.findall(r"[^\W\d_]+(?:'[^\W\d_]+)*",s)
KT=[w for s in K for w in tok(s)]
p("\nKusaal alphabetic tokens",len(KT))
lw=collections.Counter(w.lower() for w in KT)
p("types",len(lw))
p("\n## Top 40 Kusaal word forms")
p(", ".join(f"{w} {n}" for w,n in lw.most_common(40)))
# glottal
g=collections.Counter(w.lower() for w in KT if "'" in w)
p("\ntokens containing glottal apostrophe",sum(g.values()), f"{100*sum(g.values())/len(KT):.2f}% of tokens; types",len(g))
p("top glottal words:",", ".join(f"{w} {n}" for w,n in g.most_common(25)))
# sentences with special letters
p("\nsentences containing at least one of ɛ ɔ ʋ ŋ:", sum(1 for s in K if re.search("[ɛɔʋŋƐƆƲŊ]",s)))
# English words retained: lowercase ascii tokens len>=4 appearing in the paired English sentence
ret=collections.Counter(); sent_with=0; ret_tok=0
for k,e in zip(K,E):
    ew=set(w.lower() for w in tok(e))
    hits=[w for w in tok(k) if w.islower() and w.isascii() and len(w)>=4 and w in ew]
    if hits: sent_with+=1
    ret_tok+=len(hits); ret.update(hits)
p("\n## Lowercase English words (>=4 letters) that also appear in the paired English sentence")
p("sentences with >=1:",sent_with, f"{100*sent_with/len(K):.1f}%", "tokens:",ret_tok, f"{100*ret_tok/len(KT):.2f}% of Kusaal tokens","types:",len(ret))
p("top 60:",", ".join(f"{w} {n}" for w,n in ret.most_common(60)))
# capitalised tokens not sentence-initial
def caps(s):
    t=tok(s); return sum(1 for i,w in enumerate(t) if i>0 and w[0].isupper())
ck=[caps(s) for s in K]; ce=[caps(s) for s in E]
p("\nmean non-initial capitalised tokens per sentence: Kusaal",round(st.mean(ck),2),"English",round(st.mean(ce),2))
# multiword English capitalised sequences in Kusaal (e.g. Minister of Defence)
mw=collections.Counter()
for k in K:
    for m in re.finditer(r"\b([A-Z][a-z]+(?: (?:of|for|and|the) )?(?: ?[A-Z][a-z]+)+)",k):
        mw[m.group(1)]+=1
p("top capitalised multiword sequences in Kusaal side:",", ".join(f"{w} {n}" for w,n in mw.most_common(40)))
# numerals
dig=sum(1 for s in K if re.search(r"\d",s)); dige=sum(1 for s in E if re.search(r"\d",s))
p("\nsentences with digits: Kusaal",dig,f"{100*dig/len(K):.1f}%","English",dige,f"{100*dige/len(E):.1f}%")
br=sum(1 for s in K if re.search(r"\(\s*\d{1,4}\s*\)",s))
p("Kusaal sentences with a bracketed number (words-then-digits pattern candidate):",br)
yr=[m.group(0) for s in K for m in re.finditer(r"[Yy][ʋu]{1,2}m[a-zʋɛɔ]* tusir[^()]{0,80}\(\s*\d{4}\s*\)",s)]
p("year-in-words followed by bracketed year (Yʋʋm tusir ... (YYYY)):",len(yr))
for x in yr[:8]: p("   ",x)
numw=["tusir","tusa","kɔbiga","kɔbig","kɔbisi","kɔbis","pisi","pis","ayi","atan'","atan","anaasi","anu","ayuobʋ","ayuob","ayɔpɔi","ayopoi","anii","awai","yinne","yɛ","piiga","piig"]
nc=collections.Counter()
for w in KT:
    lw_=w.lower()
    for n in numw:
        if lw_==n: nc[n]+=1
p("numeral word counts:",dict(nc))
pre=collections.Counter(w.lower() for w in KT if re.match(r"(?i)(pis|kɔbʋ?i?s|kɔbig)",w))
p("tokens starting pis-/kɔbis-/kɔbig-:",", ".join(f"{w} {n}" for w,n in pre.most_common(30)))
# months / Nwadis
mo=collections.Counter(w for w in KT if re.match(r"(?i)nwadis",w))
p("Nwadis* tokens:",dict(mo.most_common(10)))
# sentence lengths
lk=[len(tok(s)) for s in K]; le=[len(tok(s)) for s in E]
p("\nmean/median alphabetic tokens: Kusaal",round(st.mean(lk),1),st.median(lk),"English",round(st.mean(le),1),st.median(le))
# spelling variant clusters
def fold(w):
    w=w.lower().replace("'","")
    for a,b in [("ʋ","u"),("ɛ","e"),("ɔ","o"),("ŋ","n")]: w=w.replace(a,b)
    w=re.sub(r"(.)\1+",r"\1",w)
    return w
cl=collections.defaultdict(collections.Counter)
for w,n in lw.items():
    if len(w)>=4: cl[fold(w)][w]+=n
multi=[(k,v) for k,v in cl.items() if len(v)>1]
multi.sort(key=lambda kv:-sum(kv[1].values()))
p("\n## Candidate spelling-variant clusters (forms that collapse when ʋ/u, ɛ/e, ɔ/o, ŋ/n, apostrophes and doubled letters are folded). Not all are true variants.")
p("clusters with >1 form:",len(multi))
for k,v in multi[:45]: p("  ",dict(v.most_common(6)))
# specific pairs
for a,b in [("zugdaan","zugraan"),("gɔmina","gɔmma"),("na'ab","naab"),("yʋʋm","yuum"),("tʋʋma","tuuma"),("nid","nidi")]:
    p(f"{a}:{lw[a]}  {b}:{lw[b]}")
# origin and tier
p("\ntier counts",collections.Counter(r['tier'] for r in rows))
p("origin counts",collections.Counter(r['alignment_origin'] for r in rows))
open(sys.argv[2],'w').write('\n'.join(out))
