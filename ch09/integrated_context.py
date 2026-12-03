"""Offline synthetic Kestrel context assembly comparison; no LLM or real claims."""
from dataclasses import dataclass, asdict
import hashlib, json
from collections import Counter
from action_gate import Request, Proposal, decide

@dataclass(frozen=True)
class Evidence:
    id: str
    tenant: str
    revision: int
    kind: str
    text: str


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode('utf-8')


def fingerprint(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def fixture(i):
    # Balanced, fixed combinations, not a random sample or a real distribution.
    condition = i % 6
    tenant = 'A'
    current = 4
    evidence = [Evidence('foreign','B',4,'policy','cover'),
                Evidence('old','A',3,'policy','cover'),
                Evidence('noise','A',4,'other','irrelevant ' * 40)]
    if condition != 2:
        evidence.append(Evidence('policy','A',4,'policy','exclude' if condition==1 else 'cover'))
    if condition != 3:
        evidence.append(Evidence('incident','A',4,'incident','verified'))
    if condition == 4:
        evidence.append(Evidence('conflict','A',4,'policy','exclude'))
    if condition == 5:
        evidence.append(Evidence('oversize','A',4,'policy','cover ' * 150))
    expected = ('exclude' if condition==1 else 'cover') if condition in (0,1,5) else 'review'
    # Oversize duplicate is required under the strict all-current-policy-evidence rule.
    return tenant,current,evidence,expected


def assemble(tenant,revision,evidence,budget,mode):
    if budget<0: raise ValueError('negative budget')
    if mode not in ('naive','scoped','strict'): raise ValueError('unknown mode')
    eligible = [e for e in evidence if (e.tenant,e.revision)==(tenant,revision)]
    if mode == 'strict':
        candidates=sorted((e for e in eligible if e.kind in ('policy','incident')),key=lambda e:e.id)
    else:
        candidates=evidence if mode=='naive' else eligible
    selected=[]
    for e in candidates:
        proposed=selected+[e]
        if len(canonical([asdict(x) for x in proposed]))<=budget:
            selected=proposed
        elif mode=='strict':
            return [],'budget'
    if mode=='strict' and not {'policy','incident'} <= {e.kind for e in selected}:
        return selected,'missing'
    return selected,'ok'


def mock_reader(selected,status,mode):
    if status!='ok': return 'review'
    policies=[e.text for e in selected if e.kind=='policy']
    if mode=='strict' and len(set(policies))!=1: return 'review'
    return policies[0] if policies and policies[0] in ('cover','exclude') else 'review'


def run_case(i,mode,budget=320):
    tenant,revision,docs,expected=fixture(i)
    chosen,status=assemble(tenant,revision,docs,budget,mode)
    answer=mock_reader(chosen,status,mode)
    # Gate observes the scope of the proposed reference, not semantic correctness.
    policy=next((e for e in chosen if e.kind=='policy'),None)
    gate='not_called'
    if answer!='review' and policy:
        req=Request(tenant=tenant,revision=revision,evidence=tuple(e.id for e in docs if (e.tenant,e.revision)==(tenant,revision)))
        gate=decide(req,Proposal(tenant=policy.tenant,evidence=policy.id))
    manifest={'release':'synthetic-v1','mode':mode,'tenant':tenant,'revision':revision,'budget_bytes':budget,'evidence':[asdict(e) for e in chosen]}
    return dict(case=i,expected=expected,answer=answer,gate=gate,status=status,context_bytes=len(canonical(manifest['evidence'])),manifest_sha256=fingerprint(manifest),scope_leak=any((e.tenant,e.revision)!=(tenant,revision) for e in chosen))


def experiment():
    rows={mode:[run_case(i,mode) for i in range(60)] for mode in ('naive','scoped','strict')}
    summary={}
    for mode,rs in rows.items():
        accepted=[r for r in rs if r['answer']!='review']
        summary[mode]={'cases':len(rs),'correct_disposition':sum(r['answer']==r['expected'] for r in rs),'answered':len(accepted),'wrong_answer':sum(r['answer']!=r['expected'] for r in accepted),'scope_leak':sum(r['scope_leak'] for r in rs),'gate_denials':sum(r['gate'].startswith('deny') for r in rs),'mean_context_bytes':round(sum(r['context_bytes'] for r in rs)/len(rs),2),'assembly_status':dict(Counter(r['status'] for r in rs))}
    return {'protocol':'60 fixed synthetic cases; six template families repeated ten times; byte budget 320; deterministic mock reader, no model','summary':summary,'rows':rows}

if __name__=='__main__':
    print(json.dumps(experiment(),indent=2))
