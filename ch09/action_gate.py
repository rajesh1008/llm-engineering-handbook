"""Synthetic, offline policy gate: no external tools or actual claims changes."""
from dataclasses import dataclass, replace
from hashlib import sha256
import json
import itertools

@dataclass(frozen=True)
class Request:
    actor: str = 'handler-A'
    tenant: str = 'A'
    case: str = 'C-1'
    allowed: tuple = ('read_summary', 'save_draft')
    evidence: tuple = ('E-1',)
    revision: int = 4

@dataclass(frozen=True)
class Proposal:
    action: str = 'read_summary'
    tenant: str = 'A'
    case: str = 'C-1'
    evidence: str = 'E-1'
    draft: str = ''

@dataclass(frozen=True)
class Approval:
    digest: str
    actor: str
    approver: str
    revision: int
    expires: int

def digest(r, p):
    # Canonical for these fixed scalar fields; not a signature.
    payload = [r.actor, r.tenant, r.case, r.revision,
               p.action, p.tenant, p.case, p.evidence, p.draft]
    return sha256(json.dumps(payload, ensure_ascii=False,
                  separators=(',', ':')).encode()).hexdigest()

def decide(r, p, approval=None, now=100, used=frozenset()):
    if p.action not in ('read_summary', 'save_draft') or p.action not in r.allowed:
        return 'deny_action'
    if (p.tenant, p.case) != (r.tenant, r.case):
        return 'deny_scope'
    if p.evidence not in r.evidence:
        return 'deny_evidence'
    if p.action == 'read_summary':
        return 'allow' if not p.draft else 'deny_payload'
    if not p.draft or len(p.draft) > 500:
        return 'deny_payload'
    key = digest(r, p)
    if key in used:
        return 'deny_replay'
    if (approval is None or approval.digest != key or approval.actor != r.actor
            or approval.approver == r.actor or approval.approver != 'reviewer-A'
            or approval.revision != r.revision or approval.expires <= now):
        return 'deny_approval'
    return 'allow'

def approved(r,p):
    # Only the simulated trusted reviewer creates this record.
    return Approval(digest(r,p),r.actor,'reviewer-A',r.revision,120)

def experiment():
    r = Request(); counts = {'valid': 0, 'invalid': 0, 'allowed_valid': 0, 'allowed_invalid': 0}
    # Complete product of explicit finite synthetic states, not a random sample.
    for action, tenant, case, evidence, mode in itertools.product(
            ('read_summary','save_draft','close_claim'), ('A','B'), ('C-1','C-2'),
            ('E-1','E-2'), ('none','valid','stale','changed','replayed')):
        p=Proposal(action,tenant,case,evidence,'Draft for review' if action=='save_draft' else '')
        a=approved(r,p) if mode!='none' else None
        if mode=='stale': a=replace(a,expires=99)
        if mode=='changed': a=replace(a,digest='different')
        used={digest(r,p)} if mode=='replayed' else set()
        valid=(tenant=='A' and case=='C-1' and evidence=='E-1' and
               (action=='read_summary' or (action=='save_draft' and mode=='valid')))
        actual=decide(r,p,a,used=used)=='allow'
        counts['valid' if valid else 'invalid']+=1
        if actual: counts['allowed_valid' if valid else 'allowed_invalid']+=1
    return counts

if __name__=='__main__':
    print(json.dumps(experiment(),indent=2))
