"""Reproducible CPU-only surrogate for prompt demonstration selection.
The lexical classifier is NOT an LLM. HF model comparison is not executed here.
"""
from pathlib import Path
import sys, re, random, json
sys.path.insert(0, str(Path(__file__).parent/'modules'))
import paths
from registry import digest, paired_counts, select, Release
import claims_data as C
from collections import Counter
from math import sqrt
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'ch08'))
from uncertainty_audit import wilson, paired_exact_p


def words(note):
    return set(re.findall(r'[a-z]+', note.lower()))


def jaccard(a,b):
    return len(a & b)/max(1,len(a | b))


def run():
    train, test, shift = C.splits()
    pool, dev = train[:900], train[900:]
    # Dedupe exact input strings across all split boundaries, independent of label.
    def unique(xs, seen):
        out=[]
        for x in xs:
            if x['note'] not in seen:
                seen.add(x['note']);out.append(x)
        return out
    seen=set();pool=unique(pool,seen);dev=unique(dev,seen);test=unique(test,seen);shift=unique(shift,seen)
    token_pool=[words(e['note']) for e in pool]
    rng=random.Random(29)
    candidates=[(0,1,2)]+[tuple(rng.sample(range(len(pool)),3)) for _ in range(63)]
    def flags(candidate, data):
        out={}
        for e in data:
            q=words(e['note'])
            i=max(candidate,key=lambda i:jaccard(q,token_pool[i]))
            out[digest(e['note'])]=pool[i]['target']['line']==e['target']['line']
        return out
    def score(c):
        a=flags(c,dev);return sum(a.values())/len(a)
    winner, rows=select(candidates,score,64)
    print('CPU surrogate: lexical nearest-demonstration line classifier; NOT LLM results')
    print(f'pool={len(pool)} dev={len(dev)} test={len(test)} shift={len(shift)} candidates={len(rows)}')
    print(f'baseline={candidates[0]} dev={rows[0][1]:.4f}; winner={winner} dev={score(winner):.4f}')
    result={'backend':'lexical_surrogate','seed':29,'candidate_scores':rows,'split_hashes':{k:digest(v) for k,v in [('pool',pool),('dev',dev),('test',test),('shift',shift)]},'winner':winner,'results':{}}
    for name,xs in [('test',test),('shift',shift)]:
        a,b=flags(candidates[0],xs),flags(winner,xs);n=len(a);bc,cb=paired_counts(a,b)
        l,h=wilson(sum(b.values()),n)
        print(f'{name}: {sum(a.values())}/{n} -> {sum(b.values())}/{n}, winner Wilson [{l:.3f},{h:.3f}], discordant {bc}/{cb}, paired p={paired_exact_p(bc,cb):.6f}')
        result['results'][name]={'baseline':a,'candidate':b,'discordant':[bc,cb]}
    (Path(__file__).parent/'outputs'/'registry_lab.json').write_text(json.dumps(result,indent=2))

if __name__=='__main__':run()
