import unittest, threading, concurrent.futures, local_lab as l
D="a"*64
class Tests(unittest.TestCase):
    def test_validation(self):
        for p in (""," ","a"*8193,"🙏"*3000,None):
            with self.subTest(p=str(p)[:8]),self.assertRaises(ValueError):l.validate(p)
        for n in (0,-1,257,True,None):
            with self.assertRaises(ValueError):l.validate("x",num_predict=n)
        with self.assertRaises(ValueError):l.validate("x","bad namespace")
        l.validate("హలో",num_predict=8)
    def test_cache_key_isolation(self):
        c=l.ExactCache();c.put("alice",D,"hello",8,"world")
        self.assertEqual(c.get("alice",D,"hello",8),"world")
        for args in [("bob",D,"hello",8),("alice","b"*64,"hello",8),("alice",D,"HELLO",8),("alice",D,"hello",9)]:
            self.assertIsNone(c.get(*args))
    def test_eviction(self):
        c=l.ExactCache(2);c.put("a",D,"1",8,"r");c.put("a",D,"2",8,"r");c.get("a",D,"1",8);c.put("a",D,"3",8,"r")
        self.assertIsNone(c.get("a",D,"2",8));self.assertEqual(c.get("a",D,"1",8),"r")
    def test_budget_reject(self):
        c=l.ExactCache(2,300);self.assertFalse(c.put("a",D,"x",8,"z"*400))
        self.assertIsNone(c.get("a",D,"x",8))
    def test_byte_budget_and_replacement(self):
        c=l.ExactCache(100,520);c.put("a",D,"1",8,"x");c.put("a",D,"2",8,"x");c.put("a",D,"1",8,"y");c.put("a",D,"3",8,"z")
        self.assertIsNone(c.get("a",D,"2",8));self.assertEqual(c.get("a",D,"1",8),"y")
        self.assertLessEqual(c._bytes,c._budget)
    def test_failed_results_never_cache(self):
        c=l.ExactCache()
        for val in (None,"",1):
            with self.assertRaises(ValueError):c.put("a",D,"x",8,val)
        self.assertIsNone(c.get("a",D,"x",8))
    def test_concurrent_namespace_isolation(self):
        c=l.ExactCache(100)
        def f(i):
            ns=f"n{i}"; c.put(ns,D,"x",8,ns)
            return c.get(ns,D,"x",8),c.get("missing",D,"x",8)
        with concurrent.futures.ThreadPoolExecutor(8) as p:r=list(p.map(f,range(64)))
        self.assertEqual(r,[(f"n{i}",None) for i in range(64)])
    def test_pre_cancel(self):
        e=threading.Event();e.set()
        with self.assertRaises(InterruptedError):l.stream_request("x",cancel=e)
    def test_bad_timeout(self):
        for t in (0,-1,float("nan"),float("inf")):
            with self.assertRaises(ValueError):l.stream_request("x",timeout=t)
    def test_percentiles(self):
        self.assertEqual(l.stats(list(range(1,101)))["p95"],95)
        self.assertEqual(l.stats([42])["p99"],42)
if __name__=="__main__": unittest.main(verbosity=2)
