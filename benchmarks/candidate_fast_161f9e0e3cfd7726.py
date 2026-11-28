from functools import lru_cache


DELTAS = (-17,-16,-15,-1,1,15,16,17)
PIECE_RAYS = {3:(0,2,5,7),4:(1,3,4,6),5:tuple(range(8))}


def ray_mask(square,delta):
    result = 0
    square += delta
    while not square&0x88:
        result |= 1<<square
        square += delta
    return result


RAYS = tuple(tuple(ray_mask(s,d) if not s&0x88 else 0 for d in DELTAS) for s in range(128))
KNIGHT_MASKS = tuple(sum(1<<(s+d) for d in (-33,-31,-18,-14,14,18,31,33) if not (s+d)&0x88) if not s&0x88 else 0 for s in range(128))
KING_ZONES = tuple(sum(1<<(s+d) for d in (0,)+DELTAS if not (s+d)&0x88) if not s&0x88 else 0 for s in range(128))


PAWN_ATTACKS = (
    tuple(sum(1<<t for t in (s-17,s-15) if 0<=t<128 and not t&0x88) if not s&0x88 else 0 for s in range(128)),
    tuple(sum(1<<t for t in (s+15,s+17) if 0<=t<128 and not t&0x88) if not s&0x88 else 0 for s in range(128)),
)
SQUARE_LIST = tuple(s for s in range(128) if not s&0x88)
PIECE_VALUES = (0,100,320,335,500,950,0,0,0,0,0,0,0)
ZONE_WEIGHTS = (0,0,2,2,3,5)
SLIDER_MASKS = {a:tuple(sum(RAYS[s][d] for d in PIECE_RAYS[a]) if not s&0x88 else 0 for s in range(128)) for a in (3,4,5)}
SLIDER_CACHE = {}
SLIDER_CACHE_LIMIT = 200000
MATERIAL_UNITS = (0,1,3,3,5,9,0,0,0,0,0,0,0,0,0,9,5,3,3,1)
SLIDER_RAYS = {a:tuple((d,DELTAS[d]>0) for d in PIECE_RAYS[a]) for a in (3,4,5)}


def dynamic_features(pos,active=None,pieces=None):
    board = pos.board
    if pieces is None:
        pieces = [(board[s],s) for s in SQUARE_LIST if board[s]]
    need_attacks = active is None or any(active[:5]) or active[7]
    need_passed = active is None or active[6]
    white_king = black_king = 0
    pawn_white = pawn_black = 0
    occupancy = own_white = own_black = 0
    material_white = material_black = 0
    queen_white = queen_black = False
    white_pawns = []
    black_pawns = []
    officers = []
    values = PIECE_VALUES
    for p,s in pieces:
        bit = 1<<s
        occupancy |= bit
        if p>0:
            own_white |= bit
            material_white += values[p]
            if p==1:
                white_pawns.append(s)
                pawn_white |= PAWN_ATTACKS[0][s]
            elif p==6:
                white_king = s
            else:
                if p==5:
                    queen_white = True
                officers.append((p,s,p,1,0))
        else:
            own_black |= bit
            material_black += values[-p]
            if p==-1:
                black_pawns.append(s)
                pawn_black |= PAWN_ATTACKS[1][s]
            elif p==-6:
                black_king = s
            else:
                if p==-5:
                    queen_black = True
                officers.append((p,s,-p,-1,1))
    f = [0.]*16
    if need_attacks:
        pressure = [0,0]
        attackers = [0,0]
        zone_white = KING_ZONES[black_king]
        zone_black = KING_ZONES[white_king]
        cache = SLIDER_CACHE
        for p,s,a,side,color in officers:
            if a==2:
                attacks = KNIGHT_MASKS[s]
            else:
                key = ((occupancy&SLIDER_MASKS[a][s])<<10)|(s<<3)|a
                attacks = cache.get(key)
                if attacks is None:
                    attacks = 0
                    rays = RAYS[s]
                    for direction,forward in SLIDER_RAYS[a]:
                        ray = rays[direction]
                        blockers = ray&occupancy
                        if blockers:
                            blocker = (blockers&-blockers).bit_length()-1 if forward else blockers.bit_length()-1
                            ray ^= RAYS[blocker][direction]
                        attacks |= ray
                    if len(cache)>=SLIDER_CACHE_LIMIT:
                        cache.clear()
                    cache[key] = attacks
            if color:
                attacks &= ~own_black
                enemy_pawns = pawn_white
                zone = (attacks&zone_black).bit_count()
            else:
                attacks &= ~own_white
                enemy_pawns = pawn_black
                zone = (attacks&zone_white).bit_count()
            f[a-2] += side*(attacks&~enemy_pawns).bit_count()
            if zone:
                attackers[color] += 1
                pressure[color] += zone*ZONE_WEIGHTS[a]
            if (1<<s)&enemy_pawns:
                f[7] -= side*values[a]/100
        if attackers[0]>=2:
            f[4] += min(100,pressure[0]**2/8)*(1 if queen_white else .4)
        if attackers[1]>=2:
            f[4] += -1*min(100,pressure[1]**2/8)*(1 if queen_black else .4)
    advantage = material_white-material_black
    if (advantage>=400 or advantage<=-400) and min(material_white,material_black)<=335:
        if advantage>0:
            loser,winner,sign = black_king,white_king,1
        else:
            loser,winner,sign = white_king,black_king,-1
        distance = abs((winner&7)-(loser&7))+abs((winner>>4)-(loser>>4))
        edge = abs((loser&7)-3.5)+abs((loser>>4)-3.5)
        f[5] = sign*(14-distance+2*edge)
    if need_passed:
        for s in white_pawns:
            rank = 7-(s>>4)
            if rank<4:
                continue
            file = s&7
            row = s>>4
            if any(-1<=(t&7)-file<=1 and (t>>4)<row for t in black_pawns):
                continue
            distance = max(abs((black_king&7)-file),abs(black_king>>4))
            f[6] += max(0,distance-(7-rank))*(rank-3)
        for s in black_pawns:
            rank = s>>4
            if rank<4:
                continue
            file = s&7
            row = s>>4
            if any(-1<=(t&7)-file<=1 and (t>>4)>row for t in white_pawns):
                continue
            distance = max(abs((white_king&7)-file),abs((white_king>>4)-7))
            f[6] += -1*max(0,distance-(7-rank))*(rank-3)
    return f


@lru_cache(maxsize=64)
def compile_weights(weights):
    tables = {}
    for side in (1,-1):
        for piece in range(1,7):
            for square in range(128):
                if square & 0x88:
                    continue
                file = square & 7
                rank = 7-(square>>4) if side==1 else square>>4
                center = 3.5-(abs(file-3.5)+abs((square>>4)-3.5))/2
                values = []
                for endgame in (False,True):
                    f = [0.]*24
                    if piece<6:
                        f[piece-1]=side
                    if piece==1:
                        f[5]=side*(rank-1)*.65
                        f[6]=side*center*.3
                        if file in (3,4) and rank in (3,4):
                            f[23]=side
                    if piece in (2,3):
                        f[6]=side*center
                        f[8 if piece==2 else 9]=side*center
                        if rank==0:
                            f[20]=-side
                    if piece==4:
                        f[10]=side*rank/7
                        if rank==6:
                            f[21]=side
                    if piece==5:
                        f[11]=side*center
                    if piece==6:
                        f[7]=side*(center if endgame else -rank*.7+(2 if file in (2,6) and rank==0 else 0))
                        if endgame:
                            f[22]=side*center
                    base=sum(x*w for x,w in zip(f,weights[:24]))
                    phase=sum(x*w for x,w in zip(f,weights[24:48]))
                    pst=side*weights[48+(piece-1)*16+(rank//2)*4+min(file,7-file)]
                    values.extend((base+pst,phase))
                tables[(piece*side,square)]=tuple(values)
    return tables,weights,{},tuple((j-144,weights[j]) for j in range(144,152) if weights[j])


def evaluate_position(pos,plan):
    tables,weights,cache,dynamic = plan[:4]
    board = pos.board
    pieces = [(board[s],s) for s in SQUARE_LIST if board[s]]
    material = 0
    for p,s in pieces:
        material += MATERIAL_UNITS[p]
    phase = 1-min(1.,material/78)
    offset = 2 if material<12 else 0
    score = 0.
    white_pawns = []
    black_pawns = []
    pawns = [white_pawns,black_pawns]
    bishops = [0,0]
    specials = []
    for p,s in pieces:
        row=tables[(p,s)]
        score += row[offset]+phase*row[offset+1]
        if p==1:
            white_pawns.append(s)
        elif p==-1:
            black_pawns.append(s)
        elif p==3:
            bishops[0]+=1
        elif p==-3:
            bishops[1]+=1
        elif p==4 or p==6 or p==-4 or p==-6:
            specials.append((p,s))
    key=(tuple(pawns[0]),tuple(pawns[1]))
    entry=cache.get(key)
    if entry is None:
        files=[[0]*8,[0]*8]
        for color in (0,1):
            for s in pawns[color]:
                files[color][s&7]+=1
        f=[0.]*24
        fixed=0.
        for color,side in ((0,1),(1,-1)):
            for file,count in enumerate(files[color]):
                if count>1:
                    fixed-=side*14*(count-1)
                    f[17]-=side*(count-1)
                if count and not (files[color][file-1] if file else 0) and not (files[color][file+1] if file<7 else 0):
                    fixed-=side*10
                    f[16]-=side*count
            for s in pawns[color]:
                file=s&7
                rank=7-(s>>4) if side==1 else s>>4
                if (weights[15] or weights[39]) and not any(abs((t&7)-file)<=1 and ((t>>4)-(s>>4))*side<0 for t in pawns[1-color]):
                    f[15]+=side*(rank/6)**2
                if (weights[18] or weights[42]) and any(abs((t&7)-file)==1 and abs((t>>4)-(s>>4))<=1 for t in pawns[color]):
                    f[18]+=side
        base=fixed+sum(f[j]*weights[j] for j in (15,16,17,18))
        ending=sum(f[j]*weights[j+24] for j in (15,16,17,18))
        entry=(files,base,ending,{})
        if len(cache)>2048:
            cache.clear()
        cache[key]=entry
    files,base,ending,shields=entry
    score+=base+phase*ending
    for color,side in ((0,1),(1,-1)):
        if bishops[color]>=2:
            score+=side*(25+weights[12]+phase*weights[36])
    for p,s in specials:
        side=1 if p>0 else -1
        color=0 if p>0 else 1
        file=s&7
        if abs(p)==4 and not files[color][file]:
            j=13 if not files[1-color][file] else 14
            score+=side*(weights[j]+phase*weights[j+24])
        elif abs(p)==6 and material>=12 and (weights[19] or weights[43]):
            shield_key=(color,s)
            count=shields.get(shield_key)
            if count is None:
                count=sum(abs((t&7)-file)<=1 and (t>>4)==(s>>4)-side for t in pawns[color])
                shields[shield_key]=count
            score+=side*(weights[19]+phase*weights[43])*count
    if dynamic:
        f = dynamic_features(pos,weights[144:],pieces)
        score += sum(f[j]*w for j,w in dynamic)
    return round(score)
