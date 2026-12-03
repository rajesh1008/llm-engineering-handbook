import unittest
from dataclasses import replace
from action_gate import Request, Proposal, approved, decide, digest, experiment

class GateTests(unittest.TestCase):
    def setUp(self):
        self.r=Request(); self.p=Proposal(action='save_draft',draft='Review evidence')
        self.a=approved(self.r,self.p)
    def test_allowed(self): self.assertEqual(decide(self.r,self.p,self.a),'allow')
    def test_scope(self): self.assertEqual(decide(self.r,replace(self.p,tenant='B'),self.a),'deny_scope')
    def test_mutation(self): self.assertEqual(decide(self.r,replace(self.p,draft='Changed'),self.a),'deny_approval')
    def test_expiry(self): self.assertEqual(decide(self.r,self.p,self.a,now=120),'deny_approval')
    def test_replay(self): self.assertEqual(decide(self.r,self.p,self.a,used={digest(self.r,self.p)}),'deny_replay')
    def test_self_approval(self): self.assertEqual(decide(self.r,self.p,replace(self.a,approver=self.r.actor)),'deny_approval')
    def test_revision(self): self.assertEqual(decide(replace(self.r,revision=5),self.p,self.a),'deny_approval')
    def test_scope_revoked(self): self.assertEqual(decide(replace(self.r,allowed=('read_summary',)),self.p,self.a),'deny_action')
    def test_matrix(self): self.assertEqual(experiment(),dict(valid=6,invalid=114,allowed_valid=6,allowed_invalid=0))
if __name__=='__main__': unittest.main(verbosity=2)
