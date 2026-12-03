import re
class Patcher:
    def __init__(self, path):
        self.path=path; self.t=open(path,encoding="utf8").read(); self.log=[]
    def sub(self, old, new, tag=""):
        pat=r"\s+".join(re.escape(w) for w in old.split())
        m=list(re.finditer(pat,self.t))
        assert len(m)==1, f"[{tag}] expected 1 match, got {len(m)} for: {old[:70]!r}"
        self.t=self.t[:m[0].start()]+new+self.t[m[0].end():]
        self.log.append(tag)
    def between(self, a, b, new, tag=""):
        i=self.t.index(a); j=self.t.index(b,i)
        assert self.t.count(a)==1
        self.t=self.t[:i]+new+self.t[j:]
        self.log.append(tag)
    def save(self):
        open(self.path,"w",encoding="utf8",newline="\n").write(self.t)
