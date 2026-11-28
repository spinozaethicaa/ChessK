import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))

NET_FILE=ROOT/'nnue_net.py'
INPUTS=768
SCALE=1/0.0036


def piece_index(piece,square88):
    code=piece-1 if piece>0 else 5-piece
    return code*64+(square88>>4)*8+(square88&7)


def active_features(board):
    return [piece_index(board[s],s) for s in range(128) if not s&0x88 and board[s]]


def sigmoid(x):
    if x<-40:
        return 0.
    if x>40:
        return 1.
    return 1/(1+math.exp(-x))


def prepare(rows,weights,blend=.3):
    import engine
    data=[]
    for row in rows:
        p=engine.Position(row['fen'])
        linear=engine.evaluate(p,weights)
        target=sigmoid(max(-1500,min(1500,row['score']))/SCALE)
        if row.get('result') is not None:
            target=(1-blend)*target+blend*row['result']
        data.append((active_features(p.board),float(linear),target))
    return data


class Network:
    def __init__(self,hidden=32,seed=1):
        rng=random.Random(seed)
        self.hidden=hidden
        self.w1=[[rng.uniform(-.05,.05) for _ in range(hidden)] for _ in range(INPUTS)]
        self.b1=[rng.uniform(.1,.4) for _ in range(hidden)]
        self.w2=[rng.uniform(-1.,1.) for _ in range(hidden)]
        self.b2=0.

    def forward(self,features):
        acc=self.b1[:]
        for f in features:
            row=self.w1[f]
            for j in range(self.hidden):
                acc[j]+=row[j]
        h=[a if 0.<a<1. else (1. if a>=1. else 0.) for a in acc]
        return acc,h,self.b2+sum(w*x for w,x in zip(self.w2,h))

    def loss(self,data):
        total=0.
        for features,linear,target in data:
            out=self.forward(features)[2]
            p=sigmoid((linear+out)/SCALE)
            total+=(p-target)**2
        return total/max(1,len(data))

    def export(self):
        return dict(hidden=self.hidden,w1=[[round(x,6) for x in row] for row in self.w1],b1=[round(x,6) for x in self.b1],w2=[round(x,6) for x in self.w2],b2=round(self.b2,6))


def train(data,held,hidden=32,epochs=20,lr=.002,batch=128,l2=1e-6,seed=1,on_epoch=None):
    net=Network(hidden,seed)
    rng=random.Random(seed)
    H=hidden
    m1=[[0.]*H for _ in range(INPUTS)]
    v1=[[0.]*H for _ in range(INPUTS)]
    mb1,vb1,mw2,vw2=[0.]*H,[0.]*H,[0.]*H,[0.]*H
    mb2=vb2=0.
    beta1,beta2,eps=.9,.999,1e-8
    step=0
    best=(net.loss(held),net.export())
    order=list(range(len(data)))
    for epoch in range(1,epochs+1):
        rng.shuffle(order)
        for start in range(0,len(order),batch):
            g1={}
            gb1=[0.]*H
            gw2=[0.]*H
            gb2=0.
            chunk=order[start:start+batch]
            for i in chunk:
                features,linear,target=data[i]
                acc,h,out=net.forward(features)
                p=sigmoid((linear+out)/SCALE)
                d=2*(p-target)*p*(1-p)/SCALE
                gb2+=d
                dacc=[0.]*H
                for j in range(H):
                    gw2[j]+=d*h[j]
                    if 0.<acc[j]<1.:
                        dacc[j]=d*net.w2[j]
                for j in range(H):
                    gb1[j]+=dacc[j]
                for f in features:
                    row=g1.get(f)
                    if row is None:
                        row=g1[f]=[0.]*H
                    for j in range(H):
                        row[j]+=dacc[j]
            n=len(chunk)
            step+=1
            c1=1-beta1**step
            c2=1-beta2**step
            for f,grad in g1.items():
                w,m,v=net.w1[f],m1[f],v1[f]
                for j in range(H):
                    g=grad[j]/n+l2*w[j]
                    m[j]=beta1*m[j]+(1-beta1)*g
                    v[j]=beta2*v[j]+(1-beta2)*g*g
                    w[j]-=lr*(m[j]/c1)/(math.sqrt(v[j]/c2)+eps)
            for j in range(H):
                g=gb1[j]/n
                mb1[j]=beta1*mb1[j]+(1-beta1)*g
                vb1[j]=beta2*vb1[j]+(1-beta2)*g*g
                net.b1[j]-=lr*(mb1[j]/c1)/(math.sqrt(vb1[j]/c2)+eps)
                g=gw2[j]/n
                mw2[j]=beta1*mw2[j]+(1-beta1)*g
                vw2[j]=beta2*vw2[j]+(1-beta2)*g*g
                net.w2[j]-=lr*20*(mw2[j]/c1)/(math.sqrt(vw2[j]/c2)+eps)
            g=gb2/n
            mb2=beta1*mb2+(1-beta1)*g
            vb2=beta2*vb2+(1-beta2)*g*g
            net.b2-=lr*20*(mb2/c1)/(math.sqrt(vb2/c2)+eps)
        held_loss=net.loss(held)
        if held_loss<best[0]:
            best=(held_loss,net.export())
        if on_epoch:
            on_epoch(dict(epoch=epoch,train=net.loss(data[:5000]),held=held_loss,best=best[0]))
    return best


def write_network(network,meta,path=NET_FILE):
    text='NETWORK = '+json.dumps(network,separators=(',',':'))+'\nMETA = '+json.dumps(meta,separators=(',',':'))+'\n'
    Path(path).write_text(text,encoding='utf-8')
    return hashlib.sha256(text.encode()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description='Train the ChessK NNUE correction network.')
    parser.add_argument('data',nargs='+')
    parser.add_argument('--weights',required=True,help='Model JSON whose linear evaluation the network corrects')
    parser.add_argument('--hidden',type=int,default=32)
    parser.add_argument('--epochs',type=int,default=20)
    parser.add_argument('--lr',type=float,default=.002)
    parser.add_argument('--l2',type=float,default=1e-6)
    parser.add_argument('--blend',type=float,default=.3)
    parser.add_argument('--output',default=str(NET_FILE))
    parser.add_argument('--report')
    args=parser.parse_args()
    data=json.loads(Path(args.weights).read_text(encoding='utf-8'))
    weights=data['weights'] if isinstance(data,dict) else data
    rows=[]
    for path in args.data:
        for line in Path(path).read_text(encoding='utf-8').splitlines():
            if line.strip():
                rows.append(json.loads(line))
    started=time.time()
    prepared=prepare(rows,weights,args.blend)
    train_rows=[row for i,row in enumerate(prepared) if (i//40)%10!=0]
    held_rows=[row for i,row in enumerate(prepared) if (i//40)%10==0]
    baseline=Network(args.hidden)
    baseline.w2=[0.]*args.hidden
    linear_loss=baseline.loss(held_rows)
    print(f'positions {len(prepared)} train {len(train_rows)} held {len(held_rows)} linear-only held loss {linear_loss:.5f} prep {time.time()-started:.0f}s',flush=True)
    best_loss,network=train(train_rows,held_rows,args.hidden,args.epochs,args.lr,l2=args.l2,on_epoch=lambda e:print(f"epoch {e['epoch']} train {e['train']:.5f} held {e['held']:.5f} best {e['best']:.5f} {time.time()-started:.0f}s",flush=True))
    meta=dict(positions=len(prepared),held=len(held_rows),linear_held_loss=linear_loss,network_held_loss=best_loss,hidden=args.hidden,epochs=args.epochs,data=[Path(p).name for p in args.data],weights=Path(args.weights).name,created=time.strftime('%Y-%m-%dT%H:%M:%S'))
    digest=write_network(network,meta,args.output)
    print('network written',args.output,digest[:16],meta,flush=True)
    if args.report:
        Path(args.report).write_text(json.dumps(dict(meta,sha256=digest),indent=1),encoding='utf-8')


if __name__=='__main__':
    main()
