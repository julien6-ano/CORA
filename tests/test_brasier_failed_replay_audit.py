import sys,tempfile,unittest,zipfile
from pathlib import Path
import numpy as np
sys.path.insert(0,'scripts')
from audit_brasier_failed_replay import compare,digest
class TestReplay(unittest.TestCase):
 def setUp(self):
  self.t=tempfile.TemporaryDirectory();self.p=Path(self.t.name);self.a=self.p/'a';self.b=self.p/'b';self.a.mkdir();self.b.mkdir()
  self.snapshot=self.p/'snapshot';self.snapshot.write_bytes(b'frozen')
  self.e1=self.p/'e1';self.e2=self.p/'e2'
  for p in (self.e1,self.e2):p.write_text('Object of type int64 is not JSON serializable')
  self.data={'observations_indices':np.arange(11,dtype=np.uint32),'reference_indices':np.arange(36,dtype=np.uint32),'observations_normalized_return':np.zeros((11,2816)),'reference_normalized_return':np.zeros((36,4096))}
  self.save()
 def tearDown(self):self.t.cleanup()
 def save(self):
  for p in (self.a,self.b):np.savez(p/'banks.npz',**self.data)
 def runaudit(self):return compare(self.a,self.b,self.e1,self.e2,self.snapshot,digest(self.snapshot),self.p/'audit.json')
 def test_valid(self):
  self.assertEqual(self.runaudit()['status'],'pass')
  with self.assertRaises(ValueError):self.runaudit()
 def test_tolerance(self):
  self.data['observations_normalized_return'][0,0]=0.0000009;np.savez(self.a/'banks.npz',**self.data)
  self.assertEqual(self.runaudit()['status'],'pass')
 def test_drift(self):
  self.data['observations_normalized_return'][0,0]=0.0000011;np.savez(self.a/'banks.npz',**self.data)
  with self.assertRaises(ValueError):self.runaudit()
  self.assertIn('"status": "fail"',(self.p/'audit.json').read_text())
 def test_index_drift(self):
  self.data['observations_indices'][0]=1;np.savez(self.a/'banks.npz',**self.data)
  with self.assertRaises(ValueError):self.runaudit()
 def test_failure_log(self):
  self.e1.write_text('different error')
  with self.assertRaises(ValueError):self.runaudit()
 def test_archive_corruption(self):
  (self.a/'banks.npz').write_bytes(b'broken')
  with self.assertRaises(zipfile.BadZipFile):self.runaudit()
 def test_shape(self):
  self.data['reference_indices']=np.arange(4);self.save()
  with self.assertRaises(ValueError):self.runaudit()
if __name__=='__main__':unittest.main()
