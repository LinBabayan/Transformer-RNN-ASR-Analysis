"""SpeechLens: compact autoregressive LSTM/Transformer ASR. Run on Colab GPU.
Usage: %run /content/SpeechLens_03_Models_and_Training.py --model lstm --epochs 15
Then repeat with --model transformer. Checkpoints resume automatically.
"""
import argparse, math, time, json, random, os, shutil
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence,pad_packed_sequence,pad_sequence
from torch.utils.data import Dataset,DataLoader
from tqdm.auto import tqdm

PROJECT=Path('/content/SpeechLens')
TAG='cd8aa65492d9'
D=192
SEED=42

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

class AcousticProjection(nn.Module):
    def __init__(self):
        super().__init__(); self.net=nn.Sequential(nn.Linear(320,D),nn.LayerNorm(D),nn.GELU(),nn.Dropout(.1))
    def forward(self,x,lengths):
        B,T,C=x.shape
        x=x.masked_fill((torch.arange(T,device=x.device)[None,:]>=lengths.to(x.device)[:,None]).unsqueeze(-1),0)
        x=F.pad(x,(0,0,0,(-T)%4)).reshape(B,-1,4*C)
        lengths=(lengths+3)//4
        pad=torch.arange(x.size(1),device=x.device)[None,:]>=lengths.to(x.device)[:,None]
        return self.net(x),lengths,pad

class Position(nn.Module):
    def __init__(self):
        super().__init__(); p=torch.arange(2048).float()[:,None]; w=torch.exp(torch.arange(0,D,2).float()*(-math.log(10000)/D)); a=torch.zeros(2048,D); a[:,0::2]=torch.sin(p*w); a[:,1::2]=torch.cos(p*w); self.register_buffer('pe',a[None],persistent=False)
    def forward(self,x): return x+self.pe[:,:x.size(1)].to(x.dtype)

class LSTM_ASR(nn.Module):
    def __init__(self,V,PAD):
        super().__init__(); self.proj=AcousticProjection(); self.emb=nn.Embedding(V,D,padding_idx=PAD)
        self.enc=nn.LSTM(D,D//2,2,batch_first=True,bidirectional=True,dropout=.1)
        self.dec=nn.LSTM(D,D,2,batch_first=True,dropout=.1)
        self.init_h=nn.Linear(D,2*D); self.init_c=nn.Linear(D,2*D)
        self.q=nn.Linear(D,D,bias=False); self.k=nn.Linear(D,D,bias=False)
        self.out=nn.Sequential(nn.Linear(2*D,D),nn.Tanh(),nn.Dropout(.1),nn.Linear(D,V))
    def encode(self,x,lengths):
        x,lengths,pad=self.proj(x,lengths)
        packed=pack_padded_sequence(x,lengths.cpu(),batch_first=True,enforce_sorted=False)
        m,(h,c)=self.enc(packed); m,_=pad_packed_sequence(m,batch_first=True,total_length=x.size(1))
        def init(z,layer): return layer(torch.cat([z[-2],z[-1]],dim=-1)).reshape(-1,2,D).transpose(0,1).contiguous()
        return m,pad,self.k(m),(init(h,self.init_h),init(c,self.init_c))
    def step(self,y,encoded,state=None,return_attention=False):
        m,pad,k,initial=encoded; h,state=self.dec(self.emb(y),initial if state is None else state)
        scores=(self.q(h)@k.transpose(1,2))/math.sqrt(D)
        a=scores.masked_fill(pad[:,None,:],float('-inf')).softmax(-1)
        logits=self.out(torch.cat([h,a@m],dim=-1))
        return logits,state,a if return_attention else None
    def forward(self,x,lengths,y): return self.step(y,self.encode(x,lengths))[0]

class Transformer_ASR(nn.Module):
    def __init__(self,V,PAD,positional=True):
        super().__init__(); self.proj=AcousticProjection(); self.emb=nn.Embedding(V,D,padding_idx=PAD); self.pos=Position(); self.positional=positional; self.PAD=PAD
        self.enc=nn.TransformerEncoder(nn.TransformerEncoderLayer(D,4,768,.1,batch_first=True,norm_first=True,activation='gelu'),3,norm=nn.LayerNorm(D),enable_nested_tensor=False)
        self.dec=nn.TransformerDecoder(nn.TransformerDecoderLayer(D,4,768,.1,batch_first=True,norm_first=True,activation='gelu'),3,norm=nn.LayerNorm(D)); self.out=nn.Linear(D,V)
    def encode(self,x,lengths):
        x,_,pad=self.proj(x,lengths); x=self.pos(x) if self.positional else x
        return self.enc(x,src_key_padding_mask=pad),pad
    def decode(self,y,encoded):
        m,pad=encoded; z=self.emb(y)*math.sqrt(D); z=self.pos(z) if self.positional else z
        causal=torch.ones(y.size(1),y.size(1),device=y.device,dtype=torch.bool).triu(1)
        return self.out(self.dec(z,m,tgt_mask=causal,tgt_key_padding_mask=y.eq(self.PAD),memory_key_padding_mask=pad))
    def forward(self,x,lengths,y): return self.decode(y,self.encode(x,lengths))

@torch.inference_mode()
def generate(model,x,lengths,BOS,EOS,PAD,max_tokens=151):
    enc=model.encode(x,lengths); y=torch.full((x.size(0),1),BOS,dtype=torch.long,device=x.device); done=torch.zeros(x.size(0),device=x.device,dtype=torch.bool); state=None
    for _ in range(max_tokens):
        if isinstance(model,LSTM_ASR): logits,state,_=model.step(y[:,-1:],enc,state)
        else: logits=model.decode(y,enc)
        logits=logits[:,-1,:].float(); logits[:,[PAD,BOS]]=float('-inf'); nxt=logits.argmax(-1); nxt=torch.where(done,EOS,nxt); y=torch.cat([y,nxt[:,None]],1); done|=nxt.eq(EOS)
        if done.all(): break
    return y[:,1:]

def edit_distance(a,b):
    prev=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        cur=[i]
        for j,y in enumerate(b,1): cur.append(min(cur[-1]+1,prev[j]+1,prev[j-1]+(x!=y)))
        prev=cur
    return prev[-1]

class SpeechDataset(Dataset):
    def __init__(self,split,root,stoi,BOS,EOS):
        self.df=pd.read_csv(root/'data'/f'{TAG}_{split}.csv',dtype={'id':str},keep_default_na=False); self.root=root/'features'/f'{TAG}_logmel_cmvn_v1_f16'/split; self.stoi=stoi; self.BOS=BOS; self.EOS=EOS
        assert len(self.df)=={'train':5000,'validation':400,'test':400}[split]
        assert all((self.root/f'{uid}.npy').is_file() for uid in self.df.id),f'Missing cached features: {split}'
    def __len__(self): return len(self.df)
    def __getitem__(self,i):
        r=self.df.iloc[i]; x=torch.from_numpy(np.load(self.root/f'{r.id}.npy',allow_pickle=False).astype(np.float32)); y=torch.tensor([self.BOS]+[self.stoi.get(c,3) for c in r.text]+[self.EOS]); return x,y,r.text,r.id,float(r.duration)

def collate(items):
    xs,ys,txt,ids,durations=zip(*items); lengths=torch.tensor([len(x) for x in xs]); x=pad_sequence(xs,batch_first=True); y=pad_sequence(ys,batch_first=True,padding_value=0); return x,lengths,y,txt,ids,durations

def save_atomic(obj,path):
    tmp=path.with_suffix('.tmp'); torch.save(obj,tmp); tmp.replace(path)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--model',choices=['lstm','transformer','transformer_no_pos'],required=True); p.add_argument('--epochs',type=int,default=15); p.add_argument('--batch-size',type=int,default=16); p.add_argument('--lr',type=float,default=3e-4); p.add_argument('--backup-dir',type=str,default=''); p.add_argument('--eval-only',action='store_true'); p.add_argument('--evaluate-test',action='store_true',help='Run held-out test only after model choices are fixed'); args=p.parse_args()
    if not torch.cuda.is_available(): raise RuntimeError('GPU not available. Restore the backed-up project in a GPU Colab runtime first.')
    dev=torch.device('cuda'); torch.set_float32_matmul_precision('high'); seed_all(SEED)
    tok=json.loads((PROJECT/'configs'/'tokenizer.json').read_text()); vocab=tok['vocab']; PAD,BOS,EOS,UNK=[tok[k] for k in ('pad_id','bos_id','eos_id','unk_id')]; assert (PAD,BOS,EOS,UNK)==(0,1,2,3) and tok['dataset_id']==TAG
    stoi={c:i for i,c in enumerate(vocab)}
    def decode(ids):
        s=[]
        for i in ids:
            if i==EOS: break
            if i not in (PAD,BOS): s.append(vocab[i] if i!=UNK else '�')
        return ''.join(s)
    data={s:SpeechDataset(s,PROJECT,stoi,BOS,EOS) for s in ('train','validation','test')}
    def loader(s,epoch=0): return DataLoader(data[s],batch_size=args.batch_size,shuffle=s=='train',generator=torch.Generator().manual_seed(SEED+epoch),collate_fn=collate,num_workers=2,pin_memory=True)
    model=(LSTM_ASR(len(vocab),PAD) if args.model=='lstm' else Transformer_ASR(len(vocab),PAD,args.model!='transformer_no_pos')).to(dev)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.01); scaler=torch.amp.GradScaler('cuda'); nparam=sum(q.numel() for q in model.parameters() if q.requires_grad)
    out=PROJECT/'results'/args.model; out.mkdir(parents=True,exist_ok=True); ck=PROJECT/'checkpoints'/args.model; ck.mkdir(parents=True,exist_ok=True)
    config={'model':args.model,'dataset_id':TAG,'hidden_dim':D,'batch_size':args.batch_size,'lr':args.lr,'vocab':vocab,'parameters':nparam,'seed':SEED}
    (out/'model_config.json').write_text(json.dumps(config,indent=2)); print('Model:',args.model,'| Parameters:',nparam,'| GPU:',torch.cuda.get_device_name(0))
    backup=Path(args.backup_dir)/args.model if args.backup_dir else None
    if backup: backup.mkdir(parents=True,exist_ok=True)
    start=1; best=float('inf'); history=[]
    latest=ck/'latest.pt'
    if not latest.exists() and backup and (backup/'latest.pt').exists():
        shutil.copy2(backup/'latest.pt',latest)
        if (backup/'best.pt').exists(): shutil.copy2(backup/'best.pt',ck/'best.pt')
    if latest.exists():
        c=torch.load(latest,map_location=dev,weights_only=True); assert c['config']==config,'Checkpoint configuration differs'; model.load_state_dict(c['model']); opt.load_state_dict(c['optimizer']); scaler.load_state_dict(c['scaler']); start=c['epoch']+1; best=c['best']; history=c['history']; print('Resuming at epoch',start)
    def loss_epoch(split,epoch,train=False):
        model.train(train); total=0.; count=0
        for x,l,y,*_ in tqdm(loader(split,epoch),desc=f'{split} {epoch}',leave=False):
            x=x.to(dev,non_blocking=True); y=y.to(dev,non_blocking=True); target=y[:,1:]; nt=int(target.ne(PAD).sum().item())
            if train: opt.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(train),torch.autocast('cuda',dtype=torch.float16):
                logits=model(x,l,y[:,:-1]); loss=F.cross_entropy(logits.reshape(-1,len(vocab)),target.reshape(-1),ignore_index=PAD,reduction='sum')/nt
            if train:
                scaler.scale(loss).backward(); scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(),1.0); scaler.step(opt); scaler.update()
            total+=loss.item()*nt; count+=nt
        return total/count
    def evaluate(split):
        model.eval(); rows=[]; elapsed=0.; speech=0.
        for x,l,y,txt,ids,durations in tqdm(loader(split),desc=f'Greedy {split}'):
            x=x.to(dev); torch.cuda.synchronize(); t=time.perf_counter()
            with torch.autocast('cuda',dtype=torch.float16): pred=generate(model,x,l,BOS,EOS,PAD)
            torch.cuda.synchronize(); dt=time.perf_counter()-t; elapsed+=dt; speech+=sum(durations)
            for uid,ref,seq,dur in zip(ids,txt,pred.cpu().tolist(),durations):
                hyp=decode(seq); rows.append(dict(id=uid,reference=ref,hypothesis=hyp,char_errors=edit_distance(ref,hyp),ref_chars=len(ref),word_errors=edit_distance(ref.split(),hyp.split()),ref_words=len(ref.split()),duration=dur,eos_generated=EOS in seq))
        df=pd.DataFrame(rows); df.to_csv(out/f'{split}_predictions.csv',index=False)
        metrics={'split':split,'samples':len(df),'CER':float(df.char_errors.sum()/df.ref_chars.sum()),'WER':float(df.word_errors.sum()/df.ref_words.sum()),'inference_seconds':elapsed,'mean_seconds_per_utterance_batched':elapsed/len(df),'real_time_factor':elapsed/speech,'eos_rate':float(df.eos_generated.mean()),'parameters':nparam,'batch_size':args.batch_size}
        (out/f'{split}_metrics.json').write_text(json.dumps(metrics,indent=2)); print(json.dumps(metrics,indent=2))
    if not args.eval_only:
        for epoch in range(start,args.epochs+1):
            seed_all(SEED+epoch); t=time.perf_counter(); tr=loss_epoch('train',epoch,True); va=loss_epoch('validation',epoch); seconds=time.perf_counter()-t
            if not math.isfinite(tr) or not math.isfinite(va): raise RuntimeError('Nonfinite loss; inspect training before continuing')
            improved=va<best; best=min(best,va); history.append(dict(epoch=epoch,train_loss=tr,val_loss=va,seconds=seconds)); print(f'Epoch {epoch:02d} | train {tr:.4f} | validation {va:.4f} | {seconds:.1f}s')
            state={'model':model.state_dict(),'optimizer':opt.state_dict(),'scaler':scaler.state_dict(),'epoch':epoch,'best':best,'history':history,'config':config}
            if improved: save_atomic(state,ck/'best.pt')
            save_atomic(state,latest); pd.DataFrame(history).to_csv(out/'history.csv',index=False)
            if backup:
                for f in [latest,ck/'best.pt']:
                    tmp=backup/(f.name+'.tmp'); shutil.copy2(f,tmp); tmp.replace(backup/f.name)
                shutil.copy2(out/'history.csv',backup/'history.csv')
    if not (ck/'best.pt').exists(): raise FileNotFoundError('No best checkpoint found')
    state=torch.load(ck/'best.pt',map_location=dev,weights_only=True); model.load_state_dict(state['model']); print('Best epoch:',state['epoch']); evaluate('validation')
    if args.evaluate_test: evaluate('test')
    print('TRAINING COMPLETE:',args.model,'|',ck)

if __name__=='__main__': main()
