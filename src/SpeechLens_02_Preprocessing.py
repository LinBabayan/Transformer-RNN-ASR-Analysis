"""SpeechLens phase 2: cache acoustic features, build tokenizer and PyTorch loaders.
Run in the Phase 1 Colab runtime, or restore the exact Phase 1 ZIP first.
"""
from pathlib import Path
import os, json, zipfile, hashlib, random, shutil
import numpy as np
import pandas as pd
import soundfile as sf
import librosa
import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from tqdm.auto import tqdm
from threadpoolctl import threadpool_limits

PROJECT = Path('/content/SpeechLens')
WORK = Path('/content/speechlens_work')
TAG = 'cd8aa65492d9'
BUNDLE = PROJECT / 'data' / f'librispeech_{TAG}.zip'
LOCAL = WORK / f'selected_{TAG}'
for folder in ('data', 'configs', 'results', 'figures', 'features', 'checkpoints'):
    (PROJECT/folder).mkdir(parents=True, exist_ok=True)
WORK.mkdir(parents=True, exist_ok=True)
SPLITS = ('train', 'validation', 'test')
EXPECTED = {'train':5000, 'validation':400, 'test':400}

def restore_data():
    required = ['config.json'] + [f'{s}.csv' for s in SPLITS]
    if all((LOCAL/p).is_file() for p in required):
        return
    if not BUNDLE.is_file():
        candidate = Path('/content')/BUNDLE.name
        if candidate.is_file():
            shutil.move(str(candidate), str(BUNDLE))
        else:
            raise FileNotFoundError(f'Phase 1 bundle missing: {BUNDLE}. Reuse the Phase 1 runtime or upload {BUNDLE.name} to /content.')
    LOCAL.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(BUNDLE) as z:
        for m in z.infolist():
            if not (LOCAL/m.filename).resolve().is_relative_to(LOCAL.resolve()):
                raise ValueError(f'Unsafe archive entry: {m.filename}')
        z.extractall(LOCAL)

restore_data()
CONFIG = json.loads((LOCAL/'config.json').read_text())
assert hashlib.sha256(json.dumps(CONFIG, sort_keys=True).encode()).hexdigest()[:12] == TAG, 'Wrong Phase 1 configuration'
SEED = CONFIG['seed']
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
splits = {s:pd.read_csv(LOCAL/f'{s}.csv',dtype={'id':str,'speaker_id':str,'chapter_id':str},keep_default_na=False) for s in SPLITS}
for s, df in splits.items():
    assert len(df)==EXPECTED[s] and df.id.is_unique and set(df.split)=={s}
    assert df.text.str.len().between(1, CONFIG['max_chars']).all()
    assert df.path.map(lambda p:(LOCAL/p).is_file()).all(), f'Audio files missing for {s}; restore the ZIP'
for i,a in enumerate(SPLITS):
    for b in SPLITS[i+1:]:
        assert not set(splits[a].speaker_id)&set(splits[b].speaker_id)
        assert not set(splits[a].id)&set(splits[b].id)
print('Dataset verified:', {s:len(df) for s,df in splits.items()})

# Learn the character alphabet from training transcriptions ONLY.
SPECIAL = ['<pad>','<bos>','<eos>','<unk>']
VOCAB = SPECIAL + sorted(set(''.join(splits['train'].text)))
STOI = {c:i for i,c in enumerate(VOCAB)}
PAD, BOS, EOS, UNK = [STOI[c] for c in SPECIAL]

def encode(text):
    return [BOS] + [STOI.get(c, UNK) for c in text] + [EOS]

def decode(ids):
    out = []
    for idx in ids:
        idx = int(idx)
        if idx == EOS: break
        if idx in (PAD,BOS): continue
        out.append(VOCAB[idx] if 0<=idx<len(VOCAB) and idx != UNK else '�')
    return ''.join(out)

assert all(decode(encode(t))==t for t in splits['train'].text)
TOKENIZER = {'dataset_id':TAG, 'vocab':VOCAB, 'pad_id':PAD, 'bos_id':BOS, 'eos_id':EOS, 'unk_id':UNK}
(PROJECT/'configs'/'tokenizer.json').write_text(json.dumps(TOKENIZER,indent=2))
print('Vocabulary size:', len(VOCAB), '|', VOCAB)

# Same definition as Phase 1: centered STFT, natural logarithm and per-bin CMVN.
# Cache float16 on disk; restore float32 for training.
FEATURE_VERSION = 'logmel_cmvn_v1_f16'
FEATURE_ROOT = PROJECT/'features'/f'{TAG}_{FEATURE_VERSION}'
FEATURE_ROOT.mkdir(parents=True, exist_ok=True)
FEATURE_META = {'dataset_id':TAG,'version':FEATURE_VERSION,'sample_rate':CONFIG['sample_rate'],
                'n_fft':CONFIG['n_fft'],'win_length':CONFIG['win_length'],'hop_length':CONFIG['hop_length'],
                'n_mels':CONFIG['n_mels'],'fmin':CONFIG['fmin'],'fmax':CONFIG['fmax'],
                'normalization':CONFIG['normalization'],'dtype':'float16'}
(FEATURE_ROOT/'config.json').write_text(json.dumps(FEATURE_META,indent=2))

def extract_features(y, sr):
    assert y.ndim == 1 and sr == CONFIG['sample_rate']
    power = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=CONFIG['n_fft'],
        win_length=CONFIG['win_length'], hop_length=CONFIG['hop_length'],
        n_mels=CONFIG['n_mels'], fmin=CONFIG['fmin'], fmax=CONFIG['fmax'],
        power=2.0, center=True)
    log = np.log(np.maximum(power,1e-10)).astype(np.float32)
    x = ((log-log.mean(axis=1,keepdims=True))/np.maximum(log.std(axis=1,keepdims=True),1e-5)).T
    assert x.ndim==2 and x.shape[1]==CONFIG['n_mels'] and np.isfinite(x).all()
    return x

def feature_path(split, uid):
    return FEATURE_ROOT/split/f'{uid}.npy'

feature_rows = []
with threadpool_limits(limits=1):
    for s, df in splits.items():
        (FEATURE_ROOT/s).mkdir(exist_ok=True)
        for row in tqdm(df.itertuples(index=False),total=len(df),desc=f'Features: {s}'):
            p = feature_path(s,row.id)
            x = None
            if p.is_file():
                try:
                    candidate = np.load(p,allow_pickle=False)
                    if candidate.ndim==2 and candidate.shape[1]==CONFIG['n_mels'] and candidate.dtype==np.float16 and np.isfinite(candidate).all():
                        x = candidate
                except (ValueError,OSError,EOFError):
                    pass
            if x is None:
                y,sr = sf.read(LOCAL/row.path,dtype='float32')
                x = extract_features(y,sr).astype(np.float16)
                tmp = p.with_suffix('.tmp')
                with tmp.open('wb') as f: np.save(f,x,allow_pickle=False)
                tmp.replace(p)
            feature_rows.append({'split':s,'id':row.id,'frames':len(x),'tokens':len(encode(row.text)),
                                 'unknown_chars':sum(c not in STOI for c in row.text)})
feature_stats = pd.DataFrame(feature_rows)
feature_stats.to_csv(PROJECT/'results'/'02_feature_lengths.csv',index=False)
summary = feature_stats.groupby('split').agg(recordings=('id','size'),min_frames=('frames','min'),
    mean_frames=('frames','mean'),max_frames=('frames','max'),max_tokens=('tokens','max'),unknown_chars=('unknown_chars','sum'))
summary.to_csv(PROJECT/'results'/'02_feature_summary.csv')
print(summary.to_string())
assert len(feature_stats)==sum(EXPECTED.values())

# Variable-length examples; True marks padding, as required by PyTorch attention.
class SpeechDataset(Dataset):
    def __init__(self, split):
        self.split=split
        self.df=splits[split].reset_index(drop=True)
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        row=self.df.iloc[i]
        x=torch.from_numpy(np.load(feature_path(self.split,row.id),allow_pickle=False).astype(np.float32))
        y=torch.tensor(encode(row.text),dtype=torch.long)
        return {'x':x,'y':y,'id':row.id,'text':row.text,'duration':float(row.duration)}

def collate_batch(items):
    xs=[i['x'] for i in items]; ys=[i['y'] for i in items]
    x_lengths=torch.tensor([len(x) for x in xs],dtype=torch.long)
    y_lengths=torch.tensor([len(y) for y in ys],dtype=torch.long)
    x=pad_sequence(xs,batch_first=True,padding_value=0.0)
    y=pad_sequence(ys,batch_first=True,padding_value=PAD)
    x_pad=torch.arange(x.shape[1])[None,:]>=x_lengths[:,None]
    return {'x':x,'x_lengths':x_lengths,'x_pad':x_pad,'decoder_in':y[:,:-1],
            'decoder_target':y[:,1:],'decoder_pad':y[:,:-1].eq(PAD),'y_lengths':y_lengths,
            'ids':[i['id'] for i in items],'texts':[i['text'] for i in items],
            'durations':torch.tensor([i['duration'] for i in items])}

def make_loaders(batch_size=16,num_workers=0):
    g=torch.Generator().manual_seed(SEED)
    return {s:DataLoader(SpeechDataset(s),batch_size=batch_size,shuffle=(s=='train'),
                        collate_fn=collate_batch,num_workers=num_workers,
                        pin_memory=torch.cuda.is_available(),generator=g if s=='train' else None)
            for s in SPLITS}

loaders=make_loaders()
batch=next(iter(loaders['train']))
assert batch['x'].shape[-1]==80
assert batch['x_pad'].sum().item()==int((batch['x'].shape[1]-batch['x_lengths']).sum())
assert torch.all(batch['decoder_in'][:,0]==BOS)
for i,text in enumerate(batch['texts']):
    assert batch['decoder_target'][i,batch['y_lengths'][i]-2]==EOS
    assert decode(batch['decoder_target'][i])==text
print('\nBatch smoke test:')
for key in ('x','x_lengths','x_pad','decoder_in','decoder_target','decoder_pad'):
    print(key,tuple(batch[key].shape),batch[key].dtype)
print('Example reference:',batch['texts'][0])
print('Decoded tokens:',decode(batch['decoder_target'][0]))
print('Cache size (GB):',round(sum(p.stat().st_size for p in FEATURE_ROOT.rglob('*.npy'))/1e9,3))
print('PHASE 2 COMPLETE — dataset, tokenizer, features and batch pipeline verified')
