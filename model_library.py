from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile
import training
from league import freeze_engine,reference_search
from engine import search


def now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def identity(model):
    return hashlib.sha256(json.dumps(dict(weights=model['weights'],revision=model.get('source_revision'),reference=model.get('reference_engine')),sort_keys=True).encode()).hexdigest()


def valid_name(name):
    reserved={'con','prn','aux','nul'}|{f'{prefix}{n}' for prefix in ('com','lpt') for n in range(1,10)}
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,63}',name) or name.endswith('.') or name.split('.')[0].lower() in reserved:
        raise ValueError('Use 1..64 letters, numbers, dots, dashes or underscores; start with a letter or number.')
    return name


def snapshot_dependencies(path):
    path=Path(path).resolve()
    found,queue=[],[path]
    while queue:
        current=queue.pop()
        for name in sorted(set(re.findall(r'from benchmarks\.([A-Za-z0-9_]+) import',current.read_text(encoding='utf-8')))):
            dependency=current.parent/(name+'.py')
            if dependency not in found and dependency!=path:
                found.append(dependency)
                if dependency.is_file():
                    queue.append(dependency)
    return found


def model_search(model):
    if not model.get('source_files'):
        return search
    folder=Path(__file__).resolve().parent/'benchmarks'
    path=Path(model['reference_engine']).resolve()
    if path.parent!=folder.resolve() or path.name not in model['source_files']:
        raise ValueError('Model engine must be a saved ChessK benchmark snapshot.')
    for name,digest in model['source_files'].items():
        if Path(name).name!=name or not re.fullmatch(r'[A-Za-z0-9_]+\.py',name):
            raise ValueError('Invalid engine snapshot filename.')
        if hashlib.sha256((folder/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Saved model engine integrity check failed.')
    return reference_search(str(path))


class ModelLibrary:
    def __init__(self,root=None):
        self.root=Path(root or training.RUNS).resolve()
        self.models=self.root/'models'
        self.jobs=self.root/'producer-jobs'
        self.models.mkdir(parents=True,exist_ok=True)
        self.jobs.mkdir(parents=True,exist_ok=True)

    def resolve_name(self,folder,name):
        valid_name(name)
        return next((p for p in folder.iterdir() if p.name.casefold()==name.casefold()),folder/name)

    def active(self):
        return read_json(self.root/'best-model.json')

    def load(self,name):
        model=read_json(self.resolve_name(self.models,name)/'checkpoint.json')
        training.validate_weights(model)
        return model

    def list_models(self):
        return [read_json(p) for p in sorted(self.models.glob('*/checkpoint.json')) if not p.parent.name.startswith('.')]

    def store(self,name,model):
        folder=self.resolve_name(self.models,name)
        if folder.exists():
            raise ValueError('Model name already exists; archived models are never overwritten.')
        weights=training.validate_weights(model)
        engine_path=Path(model['reference_engine']).resolve()
        if not engine_path.is_file():
            raise ValueError('The frozen engine is missing.')
        dependencies=snapshot_dependencies(engine_path)
        if not all(p.is_file() for p in dependencies):
            raise ValueError('A frozen engine dependency is missing.')
        staging=Path(tempfile.mkdtemp(prefix='.pending-',dir=self.models))
        bundle=staging/'source'
        bundle.mkdir()
        hashes={}
        for path in [engine_path]+dependencies:
            shutil.copyfile(path,bundle/path.name)
            hashes[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
        checkpoint=dict(model,weights=weights,model_name=name,library_saved_at=now(),source_files=hashes)
        training.atomic_json(staging/'checkpoint.json',checkpoint)
        if not staging.resolve().is_relative_to(self.models) or not folder.resolve().is_relative_to(self.models):
            raise ValueError('Model archive path escaped the library.')
        staging.rename(folder)
        return checkpoint

    def activate(self,model):
        training.validate_weights(model)
        archive=self.root/'model-activation-history'
        archive.mkdir(exist_ok=True)
        for slot in ('best','latest'):
            path=self.root/(slot+'-model.json')
            if path.exists():
                tag=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
                shutil.copyfile(path,archive/(tag+'-'+slot+'.json'))
        training.atomic_json(self.root/'latest-model.json',model)
        training.atomic_json(self.root/'best-model.json',model)

    def initialize(self):
        existing=self.active()
        if existing.get('model_name'):
            path=self.resolve_name(self.models,existing['model_name'])/'checkpoint.json'
            if path.exists() and identity(read_json(path))==identity(existing):
                return existing['model_name']
        with training.training_lease():
            active=self.active()
            if active.get('model_name'):
                name=active['model_name']
                folder=self.resolve_name(self.models,name)
                if not folder.exists():
                    self.store(name,active)
                return name
            if not active.get('reference_engine'):
                active['reference_engine'],active['source_revision']=freeze_engine()
            name='ChessK-0.2'
            folder=self.resolve_name(self.models,name)
            if folder.exists():
                archived=self.load(name)
                if identity(archived)!=identity(active):
                    raise ValueError('ChessK-0.2 already exists with different weights; no files changed.')
            else:
                archived=self.store(name,active)
            self.activate(archived)
            return name

    def use(self,name):
        with training.training_lease():
            model=self.load(name)
            model_search(model)
            self.activate(model)
            return model
