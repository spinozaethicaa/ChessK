import hashlib
import json
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parent
OUTPUT=ROOT/'benchmarks'/'tablebases'
N=64*64*64*2
KING=tuple(tuple(r*8+f for r in range(max(0,s//8-1),min(7,s//8+1)+1) for f in range(max(0,s%8-1),min(7,s%8+1)+1) if r*8+f!=s) for s in range(64))
ROOK_DIRS=((-1,0),(1,0),(0,-1),(0,1))
QUEEN_DIRS=ROOK_DIRS+((-1,-1),(-1,1),(1,-1),(1,1))


def index(wk,bk,piece,stm):
    return ((wk*64+bk)*64+piece)*2+stm


def adjacent(a,b):
    return abs(a//8-b//8)<=1 and abs(a%8-b%8)<=1


def ray_squares(start,dirs,blockers):
    result=[]
    r0,f0=start//8,start%8
    for dr,df in dirs:
        r,f=r0+dr,f0+df
        while 0<=r<8 and 0<=f<8:
            s=r*8+f
            result.append(s)
            if s in blockers:
                break
            r+=dr
            f+=df
    return result


def piece_attacks(kind,square,blockers):
    if kind=='P':
        r,f=square//8,square%8
        return [(r-1)*8+f+d for d in (-1,1) if r>0 and 0<=f+d<8]
    return ray_squares(square,ROOK_DIRS if kind=='R' else QUEEN_DIRS,blockers)


def legal(kind,wk,bk,piece,stm):
    if len({wk,bk,piece})<3 or adjacent(wk,bk):
        return False
    if kind=='P' and piece//8 in (0,7):
        return False
    if stm==0 and bk in piece_attacks(kind,piece,{wk,bk}):
        return False
    return True


def white_moves(kind,wk,bk,piece):
    for s in KING[wk]:
        if s!=piece and not adjacent(s,bk):
            yield 'K',s,None
    if kind=='P':
        r,f=piece//8,piece%8
        one=(r-1)*8+f
        if one not in (wk,bk):
            if r-1==0:
                yield 'P',one,'Q'
                yield 'P',one,'R'
            else:
                yield 'P',one,None
                two=(r-2)*8+f
                if r==6 and two not in (wk,bk):
                    yield 'P',two,None
    else:
        for s in ray_squares(piece,ROOK_DIRS if kind=='R' else QUEEN_DIRS,{wk,bk}):
            if s!=wk and s!=bk:
                yield 'X',s,None


def black_moves(kind,wk,bk,piece):
    defended=piece in KING[wk]
    for s in KING[bk]:
        if adjacent(s,wk):
            continue
        if s==piece:
            if not defended:
                yield s,True
            continue
        if s in piece_attacks(kind,piece,{wk,s}):
            continue
        yield s,False


def generate(kind,others):
    values=bytearray(b'\xff')*N
    valid=bytearray(N)
    for wk in range(64):
        for bk in range(64):
            for piece in range(64):
                for stm in (0,1):
                    if legal(kind,wk,bk,piece,stm):
                        valid[index(wk,bk,piece,stm)]=1
    for wk in range(64):
        for bk in range(64):
            for piece in range(64):
                i=index(wk,bk,piece,1)
                if valid[i] and not any(True for _ in black_moves(kind,wk,bk,piece)) and bk in piece_attacks(kind,piece,{wk,bk}):
                    values[i]=0
    level=0
    idle=0
    while True:
        level+=1
        changed=0
        stm=0 if level%2 else 1
        for wk in range(64):
            for bk in range(64):
                for piece in range(64):
                    i=index(wk,bk,piece,stm)
                    if not valid[i] or values[i]!=255:
                        continue
                    if stm==0:
                        for mover,target,promotion in white_moves(kind,wk,bk,piece):
                            if mover=='K':
                                v=values[index(target,bk,piece,1)]
                            elif promotion:
                                table=others.get(promotion)
                                stored=table[index(wk,bk,target,1)] if table is not None else 0
                                v=stored-1 if stored else 255
                            else:
                                v=values[index(wk,bk,target,1)]
                            if v!=255 and v+1==level:
                                values[i]=level
                                changed+=1
                                break
                    else:
                        worst=-1
                        escaped=False
                        for target,capture in black_moves(kind,wk,bk,piece):
                            if capture:
                                escaped=True
                                break
                            v=values[index(wk,target,piece,0)]
                            if v==255:
                                escaped=True
                                break
                            worst=max(worst,v)
                        if not escaped and worst>=0 and worst+1==level:
                            values[i]=level
                            changed+=1
        idle=0 if changed else idle+1
        if idle>=2 or level>250:
            break
    stored=bytearray(N)
    for i in range(N):
        if valid[i] and values[i]!=255:
            stored[i]=values[i]+1
    return stored


def main():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    tables={}
    manifest={}
    for kind,name in (('Q','kqk'),('R','krk'),('P','kpk')):
        started=time.time()
        others={'Q':tables.get('Q'),'R':tables.get('R')}
        data=generate(kind,others)
        tables[kind]=data
        path=OUTPUT/(name+'.bin')
        path.write_bytes(bytes(data))
        wins=[v-1 for i,v in enumerate(data) if v and i%2==0]
        manifest[name]=dict(file=path.name,sha256=hashlib.sha256(bytes(data)).hexdigest(),white_to_move_wins=len(wins),longest_mate_plies=max(wins) if wins else 0,seconds=round(time.time()-started,1))
        print(name,manifest[name],flush=True)
    (OUTPUT/'manifest.json').write_text(json.dumps(dict(format='index=((wk*64+bk)*64+piece)*2+stm, squares a8=0..h1=63, strong side white; byte 0=draw or illegal, n>0: strong side mates in n-1 plies',tables=manifest),indent=1),encoding='utf-8')


if __name__=='__main__':
    main()
