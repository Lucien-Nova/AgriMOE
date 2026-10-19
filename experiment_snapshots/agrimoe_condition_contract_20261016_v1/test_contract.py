from dataclasses import dataclass
import importlib.util
from pathlib import Path
import unittest
p=Path(__file__).with_name('run_cpu_contract.py');sp=importlib.util.spec_from_file_location('contract',p);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
@dataclass(frozen=True)
class Sem:task_id:int;crop:str
@dataclass(frozen=True)
class S2:semantics:Sem;visual_tokens:object
@dataclass(frozen=True)
class Sample:stage2:S2;question:str;answer:str
class TestContract(unittest.TestCase):
 def test_only_concepts_swapped(self):
  image=object();a=Sample(S2(Sem(1,'apple'),image),'q','a');b=Sample(S2(Sem(1,'corn'),object()),'otherq','othera')
  c=m.swap_concepts(a,b);self.assertIs(c.stage2.visual_tokens,image);self.assertEqual(c.question,a.question);self.assertEqual(c.answer,a.answer);self.assertEqual(c.stage2.semantics.crop,'corn');self.assertEqual(a.stage2.semantics.crop,'apple')
 def test_task_change_rejected(self):
  a=Sample(S2(Sem(1,'a'),object()),'q','a');b=Sample(S2(Sem(2,'b'),object()),'q','b')
  with self.assertRaises(ValueError):m.swap_concepts(a,b)
if __name__=='__main__':unittest.main()
