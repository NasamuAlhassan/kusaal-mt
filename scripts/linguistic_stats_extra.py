"""Further counts on the released corpus: adapted vs copied English loans,
look-alike characters per article, rough topic groups from English titles,
counted months (Nwadis + numeral), pronoun and sentence-initial word counts.

Usage: python scripts/linguistic_stats_extra.py corpus/kusaal_wiki_parallel_corpus.csv
"""
import csv,re,collections,sys
rows=list(csv.DictReader(open(sys.argv[1],encoding='utf-8-sig')))
K=[r['kusaal'] for r in rows]
tok=lambda s: re.findall(r"[^\W\d_]+(?:'[^\W\d_]+)*",s)
lw=collections.Counter(w.lower() for s in K for w in tok(s))
def c(*ws): return {w:lw[w] for w in ws}
print("loan pairs (adapted vs English form):")
for grp in [("sakur","sakʋr","school"),("vɔɔt","vote","votes"),("vɔɔtʋg","voting"),("paati","party"),("gɔmina","gɔmma","government"),("kooto","court"),("dakta","doctor"),("tiica","ticha","teacher"),("buuk","book"),("lɔɔr","lorry","car"),("gaana","ghana"),("minista","minister"),("prɛsidɛnt","president"),("pɔɔlis","police"),("kɔmpiuta","computer"),("baŋk","bank"),("ʋniversiti","university")]:
    print("  ",c(*grp))
hom={'υ':'ʋ','ԑ':'ɛ','ͻ':'ɔ','ᴜ':'ʋ','ʊ':'ʋ','ε':'ɛ'}
n=0;sent=0;arts=set()
for r in rows:
    k=r['kusaal'];h=sum(k.count(x) for x in hom)
    n+=h
    if h: sent+=1; arts.add(r['kus_article'])
print("homoglyph chars",n,"sentences",sent,"articles",len(arts),"of",len(set(r['kus_article'] for r in rows)))
for x in hom: print("  ",repr(x),sum(k.count(x) for k in K))
# do homoglyph articles use the proper letters too?
mixed=0
for a in arts:
    t=' '.join(r['kusaal'] for r in rows if r['kus_article']==a)
    if re.search('[ʋɛɔ]',t): mixed+=1
print("homoglyph articles that also use proper letters:",mixed)
# article topic rough tags by English title
titles=collections.Counter(r['en_article'] for r in rows)
def tag(t):
    tl=t.lower()
    if 'constituency' in tl or 'election' in tl or 'parliament' in tl: return 'constituency/election/parliament'
    if re.search(r'f\.?c\.?|football|united|club|league|athletic|sport',tl): return 'football/sport (title cue)'
    if re.search(r'district|municipal|region|town|city|village',tl): return 'district/region/place (title cue)'
    if re.search(r'university|college|school|senior high',tl): return 'education institution'
    return 'other'
pairs=collections.Counter(); arts_t=collections.Counter()
for t,n in titles.items(): pairs[tag(t)]+=n; arts_t[tag(t)]+=1
print("rough topic by English title keyword (pairs, articles):")
for k in pairs: print(f"   {k}: {pairs[k]} pairs ({100*pairs[k]/len(rows):.1f}%), {arts_t[k]} articles")
print("articles",len(titles))
# biography guess: English sentences 'was born' etc
born=sum(1 for r in rows if re.search(r'\bborn\b',r['english']))
print("English sentences containing 'born':",born)
# months: Nwadisa + number word sequences
m=collections.Counter()
for k in K:
    for x in re.finditer(r"[Nn]wadis(?:a|i)?\s+(\w+)",k): m[x.group(1)]+=1
print("word after Nwadis(a):",m.most_common(15))
# daba (days)
print("daba",lw['daba'],"daar",lw['daar'])
# pronoun counts
print(c('o','ba','bɛ','li','di','ya','ti','m','mam','fʋ','ka','onɛ','banɛ','linɛ'))
# sentence-initial words
ini=collections.Counter(tok(k)[0] for k in K if tok(k))
print("top sentence-initial words:",ini.most_common(20))
