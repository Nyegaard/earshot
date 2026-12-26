"""MiDashengLM-7B (4 bit) as a listener. Hears nothing above 8 kHz. mida.py one.wav [two.wav ...] "question"   or import Mida."""
import sys, os, numpy as np, soundfile as sf, soxr, torch, warnings
warnings.filterwarnings('ignore')
from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer
P=os.path.join(os.path.dirname(os.path.abspath(__file__)),'midasheng')
def load(p):
    x,r=sf.read(p,always_2d=True); x=soxr.resample(x.mean(1),r,16000).astype(np.float32); return x*.08/max(1e-6,float(np.sqrt((x**2).mean())))
class Mida:
    def __init__(s):
        s.net=AutoModelForCausalLM.from_pretrained(P,trust_remote_code=True,local_files_only=True,device_map={'':0}).eval(); s.tok=AutoTokenizer.from_pretrained(P,local_files_only=True); s.pro=AutoProcessor.from_pretrained(P,trust_remote_code=True,local_files_only=True)
    def inputs(s,wavs,q,names=('First recording:','Second recording:','Third recording:')):
        c=[]
        for n,w in zip(names,wavs): c+= ([{'type':'text','text':n}] if len(wavs)>1 else [])+[{'type':'audio','audio':w}]
        m=[{'role':'system','content':[{'type':'text','text':'You are a helpful language and speech assistant.'}]},{'role':'user','content':c+[{'type':'text','text':q}]}]
        return s.pro.apply_chat_template(m,tokenize=True,add_generation_prompt=True,add_special_tokens=True,return_dict=True).to(device=s.net.device,dtype=s.net.dtype)
    def say(s,wavs,q,n=120):
        with torch.no_grad(): return s.tok.batch_decode(s.net.generate(**s.inputs(wavs,q),max_new_tokens=n,do_sample=False),skip_special_tokens=True)[0].strip()
    def choose(s,wavs,q,words):
        "log odds of the first word against the second as the first thing it says"
        with torch.no_grad(): l=torch.log_softmax(s.net(**s.inputs(wavs,q)).logits[0,-1].float(),-1)
        i=[s.tok.encode(w,add_special_tokens=False)[0] for w in words]; assert i[0]!=i[1]; return float(l[i[0]]-l[i[1]]), float(l[i].exp().sum())
if __name__=='__main__': m=Mida(); print(m.say([load(p) for p in sys.argv[1:-1]],sys.argv[-1],200))
