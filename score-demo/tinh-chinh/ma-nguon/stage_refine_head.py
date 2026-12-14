import json
from pathlib import Path
import sys

import numpy as np
from scipy import sparse
from scipy.optimize import linprog
import torch
from mario_ppo.env import make_env
from mario_ppo.evaluate import load_model
from scripts.train_clean_route import choose_routes,replay


def collect(stage,model,data,choices,device):
    runs={}
    for lead,actions in sorted(choices.items()):
        runs.setdefault((0,)*lead+tuple(actions),(lead,actions))
    env=make_env(stage,**dict(data['config']['env'],eval_mode=True))
    all_features=[]
    all_logits=[]
    all_labels=[]
    try:
        for lead,commands in runs.values():
            outcome,images,controls=replay(env,commands,lead,collect=True)
            assert outcome['flag_get'] and not outcome['contact_frames']
            with torch.inference_mode():
                for i in range(0,len(images),128):
                    batch=torch.from_numpy(np.asarray(images[i:i+128])).to(device)
                    f=model.body(batch.float()/255)
                    all_features.append(f.cpu().numpy())
                    all_logits.append(model.policy(f).cpu().numpy())
            all_labels.extend(controls)
    finally:
        env.close()
    return np.concatenate(all_features),np.concatenate(all_logits),np.asarray(all_labels)


def matrix_for(features,labels,pairs,optimizable):
    row_index,rival=map(np.asarray,zip(*pairs))
    width=features.shape[1]
    class_slots={k:n for n,k in enumerate(optimizable)}
    left=np.asarray([class_slots.get(int(labels[i]),-1) for i in row_index])
    right=np.asarray([class_slots.get(int(a),-1) for a in rival])
    chosen=features[row_index]
    nums=[]; coords=[]; vals=[]
    for slots,sign in ((left,-1),(right,1)):
        good=np.where(slots>=0)[0]
        nums.append(np.repeat(good,width))
        coords.append((slots[good,None]*width+np.arange(width)).ravel())
        vals.append((sign*chosen[good]).ravel())
    return sparse.csr_matrix((np.concatenate(vals),(np.concatenate(nums),np.concatenate(coords))),
                             shape=(len(pairs),len(optimizable)*width))


def tune(stage,source,routes,output):
    torch.set_num_threads(1)
    device=torch.device('cuda')
    model,data=load_model(source,device=device)
    choices=choose_routes(json.loads(Path(routes).read_text()),True)
    f,raw,y=collect(stage,model,data,choices,device)
    gain=float(data.get('clean_route_fit',{}).get('logit_scale',1))
    raw=raw.astype(np.float64)/gain
    average=f.mean(axis=0,dtype=np.float64)
    std=np.maximum(f.std(axis=0,dtype=np.float64),.08)
    z=np.column_stack(((f-average)/std,np.ones(len(f))))
    rows=np.arange(len(y))
    original_gap=raw[rows,y,None]-raw
    original_gap[rows,y]=np.inf
    accuracy=np.argmin(original_gap,axis=1)
    hard=np.where(original_gap[rows,accuracy]<.35)[0]
    bad=np.where(original_gap[rows,accuracy]<=0)[0]
    classes=np.union1d(y[bad],accuracy[bad])
    if not len(classes):
        classes=np.union1d(y[hard],accuracy[hard])
    if not len(classes):
        classes=np.arange(raw.shape[1])
    initial={(int(j),int(accuracy[j])) for j in hard}
    print('HEAD_FIT_START',stage,len(f),len(bad),classes.tolist(),len(initial),flush=True)
    solution=None
    for wanted in (.46,.22,.09):
        pairs=set(initial)
        for num in range(18):
            which=sorted(pairs)
            if not which:which=[(int(i),int(accuracy[i])) for i in rows[:1]]
            A=matrix_for(z,y,which,classes)
            cols=A.shape[1]
            doubled=sparse.hstack((A,-A),format='csr')
            optimal=linprog(np.ones(cols*2),A_ub=doubled,b_ub=np.asarray([original_gap[i,c]-wanted for i,c in which]),
                            bounds=(0,8),method='highs',options={'time_limit':40.})
            if not optimal.success:
                print('HEAD_SOLVER',wanted,num,optimal.status,flush=True)
                break
            delta=(optimal.x[:cols]-optimal.x[cols:]).reshape(len(classes),z.shape[1])
            logits=raw.copy()
            logits[:,classes]+=z@delta.T
            gap=logits[rows,y,None]-logits
            gap[rows,y]=np.inf
            issues=np.argwhere(gap<wanted-1e-5)
            print('HEAD_PROGRESS',stage,wanted,num,len(issues),float(gap.min()),flush=True)
            if not len(issues):
                solution=delta
                break
            order=np.argsort(gap[issues[:,0],issues[:,1]])
            pairs.update(map(tuple,issues[order[:160]].tolist()))
        if solution is not None:break
    if solution is None:return
    with torch.no_grad():
        model.policy.weight.div_(gain)
        model.policy.bias.div_(gain)
        for label,adjustment in zip(classes,solution):
            weights=adjustment[:-1]/std
            extra=adjustment[-1]-average@weights
            model.policy.weight[int(label)]+=torch.from_numpy(weights).to(device,dtype=model.policy.weight.dtype)
            model.policy.bias[int(label)]+=float(extra)
        logits=model.policy(torch.from_numpy(f).to(device,dtype=model.policy.weight.dtype)).cpu().numpy()
    gap=logits[rows,y,None]-logits
    gap[rows,y]=np.inf
    margin=float(gap.min())
    errors=int((gap.min(axis=1)<=0).sum())
    print('HEAD_VERIFY',stage,errors,round(margin,5),flush=True)
    if errors:return
    scale=max(20,16+int(24/margin))
    checkpoint={k:data[k] for k in ('config','global_step')}
    checkpoint['model']={k:v.detach().cpu()*(scale if k in ('policy.weight','policy.bias') else 1)
                         for k,v in model.state_dict().items()}
    checkpoint['clean_route_fit']={'logit_scale':scale,'logit_margin':margin,'disagreements':errors,'offsets':list(choices)}
    dest=Path(output)
    dest.mkdir(parents=True,exist_ok=True)
    torch.save(checkpoint,dest/f'epoch-01-scale-{scale}.pt')


if __name__=='__main__':
    tune(*sys.argv[1:])
