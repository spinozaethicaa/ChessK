import copy
from datetime import datetime
import json
import math
from pathlib import Path
import queue
import random
import threading
import sys
import tkinter as tk
from tkinter import filedialog, messagebox
from engine import Position, DEFAULT_WEIGHTS, SQUARES, from_moves, search, square_name
from training import RUNS, validate_weights
from model_library import ModelLibrary,model_search
import runtime
import engine_server
from engine_client import EngineProcess

BG = '#c0c0c0'
MONO = ('Courier New', 10)
PIECES = {1:'♙',2:'♘',3:'♗',4:'♖',5:'♕',6:'♔',-1:'♟',-2:'♞',-3:'♝',-4:'♜',-5:'♛',-6:'♚'}


def stability(infos):
    recent = infos[-3:]
    if len(recent) < 2:
        return 'INSUFFICIENT DATA', len(recent), len(recent), 0
    same = sum(info['move'] == recent[-1]['move'] for info in recent)
    swing = (max(i['score'] for i in recent)-min(i['score'] for i in recent))/100
    label = 'STABLE' if same == len(recent) and swing <= .75 else 'MEDIUM' if same >= 2 else 'LOW'
    return label,same,len(recent),swing


def valid_model(data):
    return validate_weights(data)


class ChessKApp:
    def __init__(self, root):
        self.root = root
        root.title('CHESSK 8.0 - Chess Research System')
        root.geometry('1180x740')
        root.minsize(900,590)
        root.configure(bg=BG)
        root.option_add('*Font', ('Tahoma',9))
        root.option_add('*Background',BG)
        root.option_add('*activeBackground','#d4d4d4')
        self.events = queue.Queue()
        self.position, self.records = Position(),[]
        self.human, self.flipped, self.selected = 1,False,None
        self.busy, self.closing = False,False
        self.generation, self.infos = 0,[]
        self.search_cancel = threading.Event()
        self.search_thread = None
        self.weights, self.trained = None,None
        self.model_source = 'DEFAULT'
        self.model_name,self.searcher = None,search
        self.last_move = None
        self.legal = []
        RUNS.mkdir(exist_ok=True)
        self.log_file = RUNS / ('desktop-'+datetime.now().strftime('%Y%m%d-%H%M%S-%f')+'.jsonl')
        self.think = tk.StringVar(value='1500 ms')
        self.side = tk.StringVar(value='White')
        self.status = tk.StringVar(value='READY')
        self.position_label = tk.StringVar(value='WHITE TO MOVE')
        self.model_label = tk.StringVar(value='MODEL: DEFAULT')
        self.model_choice = tk.StringVar(value='')
        self.engine_mode = tk.StringVar(value='external' if runtime.pypy() else 'internal')
        self.ponder_on = tk.BooleanVar(value=True)
        self.engine_threads = tk.IntVar(value=1)
        self.book_on = tk.BooleanVar(value=True)
        self.time_management = tk.BooleanVar(value=True)
        self.engine_process = None
        self.engine_lock = threading.Lock()
        self.opening_book = engine_server.load_book()
        self.book_random = random.Random()
        self.build()
        self.restore()
        self.refresh_models()
        self.boot()
        self.update_position()
        root.protocol('WM_DELETE_WINDOW',self.close)
        root.bind('<F2>',lambda e:self.new_game())
        root.bind('<Control-z>',lambda e:self.undo())
        self.poll_id = root.after(50,self.poll)
        if self.position.turn != self.human and self.legal:
            root.after(200,self.engine_turn)

    def build(self):
        menu = tk.Menu(self.root,tearoff=False)
        game = tk.Menu(menu,tearoff=False)
        game.add_command(label='New game    F2',command=self.new_game)
        game.add_command(label='Undo    Ctrl+Z',command=self.undo)
        game.add_command(label='Flip board',command=self.flip)
        game.add_command(label='Export PGN...',command=self.export_pgn)
        game.add_separator()
        game.add_command(label='Exit',command=self.close)
        menu.add_cascade(label='Game',menu=game)
        model = tk.Menu(menu,tearoff=False)
        model.add_command(label='Use best model',command=self.apply_model)
        self.archive_menu = tk.Menu(model,tearoff=False,postcommand=self.fill_archive_menu)
        model.add_cascade(label='Archived models',menu=self.archive_menu)
        model.add_command(label='Use latest model',command=lambda:self.apply_model('latest'))
        model.add_command(label='Load model file...',command=self.load_model)
        model.add_command(label='Default weights',command=self.reset_model)
        menu.add_cascade(label='Model',menu=model)
        engine_menu = tk.Menu(menu,tearoff=False)
        engine_menu.add_radiobutton(label='External engine process (PyPy when configured)',variable=self.engine_mode,value='external',command=self.engine_settings_changed)
        engine_menu.add_radiobutton(label='In-process engine',variable=self.engine_mode,value='internal',command=self.engine_settings_changed)
        engine_menu.add_separator()
        engine_menu.add_checkbutton(label='Ponder on opponent time (external)',variable=self.ponder_on,command=self.engine_settings_changed)
        engine_menu.add_checkbutton(label='Opening book',variable=self.book_on,command=self.engine_settings_changed)
        engine_menu.add_checkbutton(label='Time management (0.6x-1.6x of CPU setting)',variable=self.time_management,command=self.engine_settings_changed)
        threads = tk.Menu(engine_menu,tearoff=False)
        for count in (1,2,4,8):
            threads.add_radiobutton(label=f'{count} search process'+('es' if count>1 else ''),variable=self.engine_threads,value=count,command=self.engine_settings_changed)
        engine_menu.add_cascade(label='Root-split search processes (external)',menu=threads)
        menu.add_cascade(label='Engine',menu=engine_menu)
        system = tk.Menu(menu,tearoff=False)
        system.add_command(label='Export console...',command=self.export_console)
        system.add_command(label='Cost estimate',command=self.cost)
        system.add_command(label='Commands',command=self.help)
        menu.add_cascade(label='System',menu=system)
        self.root.configure(menu=menu)
        toolbar = tk.Frame(self.root,relief='raised',bd=2)
        toolbar.pack(fill='x',padx=6,pady=(6,4))
        for label,action in [('New',self.new_game),('Undo',self.undo),('Flip',self.flip)]:
            tk.Button(toolbar,text=label,width=6,command=action,relief='raised',bd=2).pack(side='left',padx=3,pady=4)
        tk.Label(toolbar,text='You:').pack(side='left',padx=(10,0))
        tk.OptionMenu(toolbar,self.side,'White','Black').pack(side='left')
        tk.Label(toolbar,text='CPU:').pack(side='left',padx=(10,0))
        tk.OptionMenu(toolbar,self.think,'300 ms','1500 ms','4000 ms').pack(side='left')
        tk.Label(toolbar,textvariable=self.model_label,font=('Courier New',9)).pack(side='right',padx=10)
        tk.Button(toolbar,text='Apply',width=6,command=lambda:self.apply_named(self.model_choice.get()),relief='raised',bd=2).pack(side='right',padx=3,pady=4)
        self.model_menu = tk.OptionMenu(toolbar,self.model_choice,'')
        self.model_menu.configure(width=18,font=('Courier New',9))
        self.model_menu.pack(side='right')
        tk.Label(toolbar,text='Model:').pack(side='right',padx=(10,0))
        panes = tk.PanedWindow(self.root,orient='horizontal',bg=BG,sashwidth=7,bd=0,showhandle=True)
        panes.pack(fill='both',expand=True,padx=7,pady=3)
        left = tk.Frame(panes,bg=BG,bd=2,relief='sunken')
        right = tk.Frame(panes,bg=BG,bd=2,relief='sunken')
        panes.add(left,minsize=380,width=554,stretch='always')
        panes.add(right,minsize=360,stretch='always')
        tk.Label(left,text=' CHESSK / BOARD 0',anchor='w',bg='#000080',fg='white',font=('Courier New',10,'bold'),pady=4).pack(fill='x')
        self.canvas = tk.Canvas(left,bg=BG,highlightthickness=0)
        self.canvas.pack(fill='both',expand=True)
        self.canvas.bind('<Configure>',lambda e:self.draw())
        self.canvas.bind('<Button-1>',self.board_click)
        tk.Label(left,textvariable=self.position_label,anchor='w',relief='sunken',bd=1,font=MONO,padx=7,pady=5).pack(fill='x',padx=4,pady=4)
        tk.Label(right,text=' CHESSK / ENGINE CONSOLE',anchor='w',bg='#000080',fg='white',font=('Courier New',10,'bold'),pady=4).pack(fill='x')
        text_frame = tk.Frame(right,bg='#070a07')
        text_frame.pack(fill='both',expand=True)
        scrollbar = tk.Scrollbar(text_frame)
        scrollbar.pack(side='right',fill='y')
        self.console = tk.Text(text_frame,bg='#070a07',fg='#7bea77',insertbackground='#7bea77',selectbackground='#255225',font=MONO,wrap='word',bd=0,padx=12,pady=10,state='disabled',yscrollcommand=scrollbar.set)
        self.console.pack(fill='both',expand=True)
        scrollbar.config(command=self.console.yview)
        for tag,color in [('system','#b2c5aa'),('search','#72c5d9'),('move','#e0e7a0'),('train','#7bea77'),('best','#8fdcff'),('warn','#efbe64'),('error','#ff8585')]:
            self.console.tag_configure(tag,foreground=color)
        entry_frame = tk.Frame(right,bg='#070a07')
        entry_frame.pack(fill='x')
        tk.Label(entry_frame,text='>',bg='#070a07',fg='#7bea77',font=MONO).pack(side='left',padx=(12,4))
        self.command = tk.Entry(entry_frame,bg='#070a07',fg='#b4edab',insertbackground='#7bea77',font=MONO,bd=0)
        self.command.pack(side='left',fill='x',expand=True,pady=8)
        self.command.bind('<Return>',self.execute)
        self.command.insert(0,'help')
        tk.Label(self.root,textvariable=self.status,anchor='w',relief='sunken',bd=1,font=('Courier New',9),padx=6,pady=4).pack(fill='x',padx=6,pady=(3,6))

    def log(self,message,tag='system',**data):
        timestamp = datetime.now().astimezone().isoformat(timespec='milliseconds')
        self.console.configure(state='normal')
        self.console.insert('end',f'[{timestamp[11:19]}] {message}\n',tag)
        if int(self.console.index('end-1c').split('.')[0]) > 2000:
            self.console.delete('1.0','150.0')
        self.console.configure(state='disabled')
        self.console.see('end')
        try:
            with self.log_file.open('a',encoding='utf-8') as file:
                file.write(json.dumps(dict(timestamp=timestamp,category=tag,message=message,**data),ensure_ascii=False)+'\n')
        except OSError as exc:
            self.status.set(f'LOG WRITE ERROR: {exc}')

    def boot(self):
        self.log('CHESSK CHESS RESEARCH SYSTEM v8.0')
        self.log('Python / CPU / local / no external engine')
        self.log('SEARCH: PVS + alpha-beta + quiescence')
        self.log('ORDER: transpositions + killers + history')
        self.log('ELO: UNRATED | target 1000-1200')
        self.log('CONFIDENCE = search stability; not a win probability.','warn')
        self.log(f'LOG: {self.log_file.name}')
        self.log(f"ENGINE / mode={self.engine_mode.get()} / runtime: {runtime.describe()}",'system')
        if not (RUNS/'best-model.json').exists() and not (RUNS/'latest-model.json').exists():
            self.log('MODEL STORAGE EMPTY / default weights. Produce models with: python model_producer.py','train')
            self.log('Old history logs are preserved; no saved weights loaded.')
            self.log('READY. Select a piece or type help below.')
            return
        if (RUNS/'best-model.json').exists():
            try:
                best = json.loads((RUNS/'best-model.json').read_text(encoding='utf-8'))
                assessment = best.get('assessment',{})
                self.log(f"BEST CHECKPOINT {best.get('model_name','unnamed')} status={best.get('promotion','legacy')}",'best')
                if 'score' in assessment:
                    label = 'USER-SELECTED / PARTIAL MATCH' if best.get('verified') is False else 'VERIFIED MATCH'
                    self.log(f"{label} score={assessment['score']:.1%} games={assessment['games']}",'best')
            except (OSError,ValueError,KeyError):
                self.log('BEST CHECKPOINT could not be read.','warn')
        self.log('TRAINING: python model_producer.py / named models / 70% gate','train')
        self.log('READY. Select a piece or type help below.')

    def restore(self):
        try:
            data = json.loads((RUNS/'desktop-state.json').read_text(encoding='utf-8'))
            self.position,self.records = from_moves(data.get('moves',[]))
            self.human = 1 if data.get('human',1) == 1 else -1
            settings = data.get('engine') if isinstance(data.get('engine'),dict) else {}
            if settings.get('mode') in ('external','internal'):
                self.engine_mode.set(settings['mode'])
            for variable,key in ((self.ponder_on,'ponder'),(self.book_on,'book'),(self.time_management,'time_management')):
                if isinstance(settings.get(key),bool):
                    variable.set(settings[key])
            if settings.get('threads') in (1,2,4,8):
                self.engine_threads.set(settings['threads'])
            self.side.set('White' if self.human == 1 else 'Black')
            self.flipped = self.human == -1
            if data.get('weights') is not None:
                self.weights = valid_model(data)
                self.model_source = data.get('model_source','TRAINED')
                if data.get('model_name'):
                    archived=ModelLibrary(RUNS).load(data['model_name'])
                    if valid_model(archived)==self.weights:
                        self.searcher=model_search(archived)
                        self.model_name=archived['model_name']
            self.last_move = self.position.history[-1][0] if self.position.history else None
        except (OSError,ValueError,KeyError,IndexError):
            self.position,self.records = Position(),[]
        self.model_label.set('MODEL: '+self.model_source if self.weights else 'MODEL: DEFAULT')
        if self.model_name:
            self.model_label.set('MODEL: '+self.model_name)
        for name in ('best-model.json','latest-model.json'):
            try:
                candidate = json.loads((RUNS/name).read_text(encoding='utf-8'))
                valid_model(candidate)
                self.trained = candidate
                break
            except (OSError,ValueError):
                self.trained = None

    def save(self):
        try:
            temporary = RUNS/'desktop-state.tmp'
            temporary.write_text(json.dumps(dict(moves=[r['uci'] for r in self.records],human=self.human,weights=self.weights,model_source=self.model_source,model_name=self.model_name,engine=dict(mode=self.engine_mode.get(),ponder=self.ponder_on.get(),threads=self.engine_threads.get(),book=self.book_on.get(),time_management=self.time_management.get()))),encoding='utf-8')
            temporary.replace(RUNS/'desktop-state.json')
        except OSError as exc:
            self.log(f'SAVE ERROR: {exc}','error')

    def update_position(self):
        status = self.position.status()
        self.legal = self.position.moves() if status in ('playing','check') else []
        turn = 'WHITE' if self.position.turn == 1 else 'BLACK'
        text = f'{turn} TO MOVE' + (' / CHECK' if status == 'check' else '')
        if status == 'mate':
            text = 'CHECKMATE / '+('CHESSK WINS' if self.position.turn == self.human else 'YOU WIN')
        elif status in ('draw','stalemate'):
            text = 'DRAW / '+status.upper()
        if self.busy:
            text += ' / THINKING...'
        self.position_label.set(text)
        self.status.set(f"{'THINKING' if self.busy else 'READY'} | ply={len(self.records)} | side={'WHITE' if self.human == 1 else 'BLACK'} | F2=new Ctrl+Z=undo")
        self.draw()

    def draw(self):
        canvas = self.canvas
        width,height = canvas.winfo_width(),canvas.winfo_height()
        if width < 20 or height < 20:
            return
        cell = max(1,(min(width,height)-48)//8)
        x0,y0 = (width-cell*8)//2,(height-cell*8)//2
        self.geometry = x0,y0,cell
        canvas.delete('all')
        targets = {m.end for m in self.legal if m.start == self.selected}
        check = self.position.board.index(self.position.turn*6) if self.position.in_check() else -1
        for row in range(8):
            for col in range(8):
                r,f = (7-row,7-col) if self.flipped else (row,col)
                s = r*16+f
                x,y = x0+col*cell,y0+row*cell
                fill = '#e0dfd0' if (r+f)%2 == 0 else '#75857a'
                if self.last_move and s in (self.last_move.start,self.last_move.end):
                    fill = '#b4ba7f' if (r+f)%2 == 0 else '#9ba46f'
                if s == check:
                    fill = '#ac6760'
                canvas.create_rectangle(x,y,x+cell,y+cell,fill=fill,outline=fill)
                if s == self.selected:
                    canvas.create_rectangle(x+2,y+2,x+cell-2,y+cell-2,outline='#000080',width=3)
                if s in targets:
                    canvas.create_oval(x+cell*.4,y+cell*.4,x+cell*.6,y+cell*.6,fill='#415449',outline='')
                p = self.position.board[s]
                if p:
                    canvas.create_text(x+cell/2,y+cell/2,text=PIECES[p],font=('Segoe UI Symbol',max(14,int(cell*.65))),fill='#151a16')
        canvas.create_rectangle(x0-1,y0-1,x0+8*cell+1,y0+8*cell+1,outline='#303030',width=2)
        for i in range(8):
            canvas.create_text(x0+i*cell+cell/2,y0+8*cell+14,text='abcdefgh'[7-i if self.flipped else i],font=MONO)
            canvas.create_text(x0-14,y0+i*cell+cell/2,text=str(i+1 if self.flipped else 8-i),font=MONO)

    def board_click(self,event):
        if self.busy or self.position.turn != self.human or not self.legal:
            return
        x0,y0,cell = getattr(self,'geometry',(0,0,1))
        col,row = (event.x-x0)//cell,(event.y-y0)//cell
        if not (0 <= col < 8 and 0 <= row < 8):
            return
        r,f = (7-row,7-col) if self.flipped else (row,col)
        s = r*16+f
        options = [m for m in self.legal if m.start == self.selected and m.end == s]
        if options:
            if len(options) > 1:
                self.promote(options)
            else:
                self.human_move(options[0])
        else:
            self.selected = s if self.position.board[s]*self.human > 0 and s != self.selected else None
            self.draw()

    def promote(self,options):
        dialog = tk.Toplevel(self.root)
        dialog.title('Promotion')
        dialog.resizable(False,False)
        dialog.transient(self.root)
        tk.Label(dialog,text='Promote pawn to:').pack(padx=20,pady=10)
        buttons = tk.Frame(dialog)
        buttons.pack(padx=15,pady=12)
        def choose(m):
            dialog.destroy()
            self.human_move(m)
        for m in options:
            tk.Button(buttons,text={5:'Queen',4:'Rook',3:'Bishop',2:'Knight'}[m.promotion],command=lambda m=m:choose(m)).pack(side='left',padx=5)
        dialog.grab_set()

    def commit(self,m,source):
        san = self.position.san(m)
        self.position.make(m)
        self.records.append(dict(uci=m.uci(),san=san))
        self.last_move,self.selected = m,None
        self.log(f'{source} MOVE {m.uci()} ({san})','move',uci=m.uci(),san=san,fen=self.position.fen())
        self.save()
        self.update_position()
        if not self.legal:
            self.log(self.position_label.get(),'warn')

    def human_move(self,m):
        if self.busy or self.position.turn != self.human:
            return
        self.commit(m,'HUMAN')
        if self.legal:
            self.root.after(40,self.engine_turn)

    def engine_turn(self):
        if self.busy or self.closing or self.position.turn == self.human or not self.legal:
            return
        self.busy = True
        self.generation += 1
        token = self.generation
        self.infos = []
        self.search_cancel = threading.Event()
        cancel = self.search_cancel
        context = self.position.__dict__.pop('search_context',None)
        pos,weights = copy.deepcopy(self.position),list(self.weights or DEFAULT_WEIGHTS)
        searcher=self.searcher
        records=[record['uci'] for record in self.records]
        if context is not None:
            pos.search_context = context
        limit = int(self.think.get().split()[0])
        self.log(f'SEARCH START budget={limit}ms model={"TRAINED" if self.weights else "DEFAULT"}','search')
        self.update_position()
        external = self.engine_mode.get() == 'external' and (self.model_name or not self.weights)
        soft = self.time_management.get()
        book_on = self.book_on.get()
        model_name = self.model_name if self.weights else None
        threads = self.engine_threads.get()
        def worker():
            try:
                if external:
                    process = self.ensure_engine(model_name,threads,book_on)
                    result = process.think(records,limit,soft,on_info=lambda info:self.events.put(('info',token,info)),should_stop=cancel.is_set)
                    result['infos'] = []
                    self.events.put(('best',token,result))
                    return
                legal = [m.uci() for m in pos.moves()]
                choice = engine_server.book_move(self.opening_book,pos.fen(),legal,self.book_random) if book_on else None
                if choice:
                    self.events.put(('best',token,dict(move=choice,score=0,depth=0,nodes=0,elapsed=0,infos=[],source='book',pv=[choice])))
                    return
                working=pos
                if searcher is not search:
                    working=sys.modules[searcher.__module__].Position()
                    for uci in records:
                        if working.play(uci) is None:
                            raise ValueError('Saved engine cannot reconstruct this game.')
                    if working.fen()!=pos.fen():
                        raise ValueError('Saved engine position mismatch.')
                    if context is not None:
                        working.search_context=context
                options = {}
                if soft and 'soft_ms' in searcher.__code__.co_varnames:
                    options = dict(time_ms=int(limit*1.6),soft_ms=int(limit*.6))
                result = searcher(working,time_ms=options.pop('time_ms',limit),weights=weights,on_info=lambda info:self.events.put(('info',token,info)),should_stop=cancel.is_set,**options)
                result['_context'] = getattr(working,'search_context',None)
                self.events.put(('best',token,result))
            except Exception as exc:
                self.events.put(('search_error',token,str(exc)))
        self.search_thread = threading.Thread(target=worker,daemon=True)
        self.search_thread.start()

    def new_game(self):
        if self.records and not messagebox.askyesno('ChessK','Start a new game and replace the current game?',parent=self.root):
            return
        self.search_cancel.set()
        self.generation += 1
        self.busy = False
        self.position,self.records,self.selected,self.last_move = Position(),[],None,None
        self.human = 1 if self.side.get() == 'White' else -1
        self.flipped = self.human == -1
        self.log('NEW GAME / human='+('WHITE' if self.human == 1 else 'BLACK'))
        self.save()
        self.update_position()
        if self.human == -1:
            self.root.after(100,self.engine_turn)

    def undo(self):
        if not self.records:
            return
        self.search_cancel.set()
        self.generation += 1
        count = 1 if self.busy or self.position.turn != self.human else min(2,len(self.records))
        self.busy = False
        for _ in range(count):
            self.position.undo()
            self.records.pop()
        self.last_move = self.position.history[-1][0] if self.position.history else None
        self.selected = None
        self.log(f'UNDO {count} ply')
        self.save()
        self.update_position()
        if self.position.turn != self.human and self.legal:
            self.root.after(100,self.engine_turn)

    def flip(self):
        self.flipped = not self.flipped
        self.draw()

    def apply_model(self,source='best'):
        if self.busy:
            self.log('Wait for the search to finish before applying a model.','warn')
            return
        if source in ('best','latest'):
            try:
                candidate = json.loads((RUNS/('best-model.json' if source == 'best' else 'latest-model.json')).read_text(encoding='utf-8'))
                valid_model(candidate)
                self.trained = candidate
            except (OSError,ValueError) as exc:
                self.log(f'MODEL ERROR / {source} checkpoint unavailable: {exc}','error')
                return
        if not self.trained:
            self.log('MODEL ERROR / no saved training model found.','error')
            return
        try:
            selected_search=model_search(self.trained)
            selected_weights=list(valid_model(self.trained))
        except (OSError,ValueError) as error:
            self.log('MODEL ERROR / '+str(error),'error')
            return
        self.weights = selected_weights
        self.searcher=selected_search
        self.model_name=self.trained.get('model_name')
        self.position.__dict__.pop('search_context',None)
        self.model_source = source.upper()
        self.model_label.set('MODEL: '+self.model_source)
        if self.model_name:
            self.model_label.set('MODEL: '+self.model_name)
            self.log('MODEL NAME / '+self.model_name,'best')
        self.log(f'MODEL APPLIED source={source} '+str([round(w,3) for w in self.weights]),'train')
        if self.model_name:
            self.model_choice.set(self.model_name)
        self.save()

    def ensure_engine(self,model_name,threads,book):
        with self.engine_lock:
            if self.engine_process is None or not self.engine_process.alive():
                self.engine_process = EngineProcess()
                self.events.put(('engine_info',0,'ENGINE PROCESS / '+self.engine_process.identity))
            self.engine_process.configure(model_name,threads,book)
            return self.engine_process

    def engine_settings_changed(self):
        self.save()
        mode = self.engine_mode.get()
        if mode == 'external' and not runtime.pypy():
            self.log('ENGINE / external process uses this Python; set runtime.json "pypy" for a faster engine.','warn')
        self.log(f"ENGINE / mode={mode} ponder={'on' if self.ponder_on.get() else 'off'} book={'on' if self.book_on.get() else 'off'} time_management={'on' if self.time_management.get() else 'off'} processes={self.engine_threads.get()}",'system')

    def archived_models(self):
        try:
            return ModelLibrary(RUNS).list_models()
        except (OSError,ValueError):
            return []

    def refresh_models(self):
        names = [model['model_name'] for model in self.archived_models()]
        menu = self.model_menu['menu']
        menu.delete(0,'end')
        for name in names:
            menu.add_radiobutton(label=name,variable=self.model_choice,value=name)
        if self.model_name in names:
            self.model_choice.set(self.model_name)
        elif self.model_choice.get() not in names:
            self.model_choice.set(names[-1] if names else '')
        return names

    def fill_archive_menu(self):
        self.archive_menu.delete(0,'end')
        best = self.best_name()
        models = self.archived_models()
        for model in models:
            name = model['model_name']
            tags = ('  [active]' if name == self.model_name else '')+('  [best]' if name == best else '')
            self.archive_menu.add_command(label=name+tags,command=lambda name=name:self.apply_named(name))
        if not models:
            self.archive_menu.add_command(label='No archived models',state='disabled')

    def best_name(self):
        try:
            return json.loads((RUNS/'best-model.json').read_text(encoding='utf-8')).get('model_name')
        except (OSError,ValueError):
            return None

    def list_archived(self):
        best = self.best_name()
        models = self.archived_models()
        if not models:
            self.log('MODELS / no archived named models found.','warn')
            return
        self.log('MODELS / * = active in this GUI, [best] = producer best (apply)','best')
        for model in models:
            name = model['model_name']
            q = model.get('assessment') or {}
            evidence = f"{q['score']:.1%} / {q['games']} games" if 'score' in q else 'no recorded score'
            status = 'verified' if model.get('verified') else 'user-selected'
            mark = '*' if name == self.model_name else ' '
            self.log(f"{mark} {name:<24} {status:<13} {evidence}{'  [best]' if name == best else ''}")

    def apply_named(self,name):
        if not name:
            self.log('MODEL ERROR / choose an archived model first.','error')
            return
        if self.busy:
            self.log('Wait for the search to finish before applying a model.','warn')
            return
        try:
            model = ModelLibrary(RUNS).load(name)
        except (OSError,ValueError) as error:
            self.log('MODEL ERROR / '+str(error),'error')
            return
        previous = self.trained
        self.trained = model
        self.apply_model('archive')
        if self.model_name != model['model_name']:
            self.trained = previous
            return
        q = model.get('assessment') or {}
        evidence = f"{q['score']:.2%} over {q['games']} games" if 'score' in q else 'no recorded score'
        self.log(f"MODEL ENGINE / {Path(model['reference_engine']).name} / {'verified' if model.get('verified') else 'user-selected'} / {evidence}",'best')

    def reset_model(self):
        if self.busy:
            self.log('Wait for search to finish.','warn')
            return
        self.weights = None
        self.model_name,self.searcher = None,search
        self.model_source = 'DEFAULT'
        self.model_label.set('MODEL: DEFAULT')
        self.log('MODEL RESET / handcrafted weights active')
        self.save()

    def load_model(self):
        if self.busy:
            self.log('Wait for the search to finish before loading a model.','warn')
            return
        path = filedialog.askopenfilename(parent=self.root,title='ChessK model',filetypes=[('JSON model','*.json')])
        if path:
            try:
                data = json.loads(Path(path).read_text(encoding='utf-8'))
                valid_model(data)
                self.trained = data
                self.apply_model('loaded')
            except (OSError,ValueError) as exc:
                self.log(f'MODEL ERROR: {exc}','error')

    def cost(self,watts=45.,tariff=3.,hours=1.):
        self.log(f'COST assumptions: {watts:g}W x {tariff:g} TL/kWh','system')
        self.log(f'     {hours:g}h = {watts/1000*hours:.5f} kWh = {watts/1000*hours*tariff:.5f} TL')
        self.log('     API/cloud/software: 0 TL. Energy is an estimate, not a power measurement.')

    def help(self):
        for line in ['COMMANDS','  new | undo | flip | think','  play e2e4','  apply | apply-latest (producer best / latest slot)','  models | model NAME (play an archived named model)','ENGINE MENU','  external PyPy process, ponder, opening book,','  time management, root-split search processes','  default | status | help','  cost [watts tariff_TL_kWh hours]','MODELS','  New models are produced in a terminal: python model_producer.py','  produce NAME / status / stop / resume NAME (see MODEL-PRODUCER.md)','  Each archived model plays with its own archived engine.','CONFIDENCE: search stability, not win probability or Elo.']:
            self.log(line)

    def execute(self,event=None):
        command = self.command.get().strip()
        self.command.delete(0,'end')
        self.log('> '+command)
        parts = command.lower().split()
        if not parts:
            return
        name = parts[0]
        try:
            if name == 'help':
                self.help()
            elif name == 'new':
                self.new_game()
            elif name == 'undo':
                self.undo()
            elif name == 'flip':
                self.flip()
            elif name in ('train','train-latest','train-fresh','profile','workers','stop'):
                self.log('TRAINING MOVED / run python model_producer.py in a terminal (produce NAME, status, stop).','warn')
            elif name == 'apply':
                self.apply_model()
            elif name == 'models':
                self.refresh_models()
                self.list_archived()
            elif name == 'model' and len(parts) == 2:
                self.apply_named(parts[1])
                self.refresh_models()
            elif name == 'apply-latest':
                self.apply_model('latest')
            elif name == 'default':
                self.reset_model()
            elif name == 'cost':
                values = [float(p) for p in parts[1:]]
                if values and (len(values) != 3 or not all(math.isfinite(v) and v >= 0 for v in values)):
                    raise ValueError('cost watts tariff hours')
                self.cost(*values)
            elif name == 'status':
                self.log('FEN '+self.position.fen())
                self.log(f'legal={len(self.legal)} model={self.model_label.get()}')
            elif name == 'think':
                self.engine_turn()
            elif name == 'play' and len(parts) == 2:
                move = next((m for m in self.legal if m.uci() == parts[1]),None)
                if move is None or self.busy or self.position.turn != self.human:
                    raise ValueError('It is not your turn or the move is illegal.')
                self.human_move(move)
            else:
                self.log('UNKNOWN COMMAND / type help.','warn')
        except (ValueError,IndexError) as exc:
            self.log(str(exc),'error')

    def poll(self):
        for _ in range(60):
            try:
                kind,token,data = self.events.get_nowait()
            except queue.Empty:
                break
            if kind in ('info','best','search_error') and token != self.generation:
                continue
            if kind == 'info':
                self.infos.append(data)
                label,same,total,swing = stability(self.infos)
                nps = round(data['nodes']/max(.001,data['elapsed']/1000))
                self.log(f"SEARCH d={data['depth']} best={data['move']} eval={data['score']/100:+.2f}\n       nodes={data['nodes']} nps={nps} t={data['elapsed']}ms\n       CONFIDENCE={label} stable={same}/{total} swing={swing:.2f}",'search',search=data)
            elif kind == 'best':
                self.busy = False
                context = data.pop('_context',None)
                if context is not None:
                    self.position.search_context = context
                label,same,total,swing = stability(self.infos)
                source = data.get('source','search')
                pv = data.get('pv') or []
                self.log(f"DECISION {data['move']} / CONFIDENCE={label} / source={source}\n         depth={data['depth']} nodes={data['nodes']} time={data['elapsed']}ms"+(f"\n         PV {' '.join(pv[:8])}" if len(pv) > 1 else ''),'move',search=data)
                m = next((m for m in self.legal if m.uci() == data['move']),None)
                if m:
                    self.commit(m,'ENGINE')
                self.update_position()
                if source != 'book' and len(pv) > 1 and self.ponder_on.get() and self.engine_process is not None and self.engine_mode.get() == 'external' and self.legal:
                    try:
                        self.engine_process.ponder(pv[1],int(self.think.get().split()[0]))
                        self.log(f'PONDER {pv[1]} / thinking on the expected reply during your turn','search')
                    except (OSError,RuntimeError) as exc:
                        self.log('PONDER ERROR / '+str(exc),'warn')
            elif kind == 'engine_info':
                self.log(data,'system')
            elif kind == 'search_error':
                self.busy = False
                self.log('SEARCH ERROR: '+data,'error')
                self.update_position()
        if not self.closing:
            self.poll_id = self.root.after(50,self.poll)

    def export_console(self):
        path = filedialog.asksaveasfilename(parent=self.root,defaultextension='.txt',initialfile='chessk-console.txt')
        if path:
            try:
                Path(path).write_text(self.console.get('1.0','end-1c'),encoding='utf-8')
                self.log('CONSOLE SAVED '+path)
            except OSError as exc:
                self.log(str(exc),'error')

    def export_pgn(self):
        path = filedialog.asksaveasfilename(parent=self.root,defaultextension='.pgn',initialfile='chessk.pgn')
        if not path:
            return
        status = self.position.status()
        result = ('0-1' if self.position.turn == 1 else '1-0') if status == 'mate' else '1/2-1/2' if status in ('draw','stalemate') else '*'
        text = f'[Event "ChessK Desktop"]\n[White "{"Human" if self.human == 1 else "ChessK"}"]\n[Black "{"ChessK" if self.human == 1 else "Human"}"]\n[Result "{result}"]\n\n'
        for i,r in enumerate(self.records):
            text += (f'{i//2+1}. ' if i%2 == 0 else '')+r['san']+' '
        try:
            Path(path).write_text(text+result,encoding='utf-8')
            self.log('PGN SAVED '+path)
        except OSError as exc:
            self.log(str(exc),'error')

    def close(self):
        self.closing = True
        if getattr(self,'poll_id',None):
            self.root.after_cancel(self.poll_id)
            self.poll_id = None
        self.search_cancel.set()
        self.generation += 1
        self.save()
        if self.engine_process is not None:
            threading.Thread(target=self.engine_process.close,daemon=True).start()
        self.status.set('SHUTDOWN / waiting for checkpoint...')
        self.finish_close()

    def finish_close(self):
        self.poll()
        if any(thread and thread.is_alive() for thread in (self.search_thread,)):
            self.root.after(100,self.finish_close)
        else:
            self.root.destroy()


def main():
    import argparse
    import multiprocessing
    multiprocessing.freeze_support()
    parser = argparse.ArgumentParser(description='ChessK desktop chess')
    parser.add_argument('--model',choices=('best','latest'))
    args = parser.parse_args()
    root = tk.Tk()
    app = ChessKApp(root)
    if args.model:
        app.apply_model(args.model)
    root.mainloop()


if __name__ == '__main__':
    main()
