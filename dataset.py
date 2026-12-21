"""Local image catalog. Groups represent device, physical pack or unassigned images."""
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile
import hashlib
import os
import sqlite3
import random
import re
from contextlib import closing
from PIL import Image,ImageOps,UnidentifiedImageError
import numpy as np

ROOT=Path(__file__).resolve().parent
HOME=Path(os.environ.get("MEDSCAN_HOME",ROOT/"private"))
DEMO=ROOT/"demo"
SIZE=96
Image.MAX_IMAGE_PIXELS=36000000


def decode(raw):
    if not 0<len(raw)<=12*1024**2:
        raise ValueError("Select a nonempty photo under 12 MB.")
    try:
        with Image.open(BytesIO(raw)) as src:
            if src.format not in ('JPEG','WEBP','PNG') or min(src.size)<64 or src.width*src.height>36000000:
                raise ValueError("Use a JPG, PNG or WebP from 64 pixels up to 36 megapixels.")
            im=ImageOps.exif_transpose(src).convert("RGB")
            im.thumbnail((1280,1280))
            return im
    except (Image.DecompressionBombError,UnidentifiedImageError,OSError) as exc:
        raise ValueError("Invalid or oversized image.") from exc


def feature(image):
    return np.asarray(image.resize((SIZE,SIZE),Image.Resampling.BILINEAR),dtype=np.float32)/255


def connect():
    HOME.mkdir(parents=True,exist_ok=True)
    con=sqlite3.connect(HOME/'photos.sqlite',timeout=15)
    con.execute('CREATE TABLE IF NOT EXISTS photos (key TEXT PRIMARY KEY,label TEXT,pack TEXT,picture BLOB)')
    return con


def add(label,pack,raw):
    label=' '.join(label.split())
    pack=pack.strip().lower() or 'unassigned'
    if not 2<=len(label)<=65 or not re.fullmatch(r'[a-z0-9_-]{1,32}',pack):
        raise ValueError('Use a label of 2–65 characters and a pack ID with letters, numbers, _ or -.')
    im=decode(raw)
    key=hashlib.sha256(im.tobytes()).hexdigest()
    buf=BytesIO()
    im.save(buf,format='JPEG',quality=91)
    with closing(connect()) as con,con:
        con.execute("BEGIN IMMEDIATE")
        if con.execute('SELECT 1 FROM photos WHERE key=?',(key,)).fetchone():
            raise ValueError("That photo is already in the dataset.")
        for (name,) in con.execute("SELECT DISTINCT label FROM photos"):
            if name.casefold()==label.casefold():
                label=name
        con.execute("INSERT INTO photos VALUES(?,?,?,?)",(key,label,pack,buf.getvalue()))
    return key


def records(mode):
    if mode=='demo' and not DEMO.is_dir():
        with ZipFile(ROOT/'demo.zip') as archive:
            return [tuple(key.split('/')[1:3])+(key[5:],) for key in sorted(archive.namelist())
                    if key.startswith('demo/') and key.endswith('.jpg') and key.count('/')==3]
    if mode in ('demo','real'):
        base=ROOT/mode
        return [(f.parent.parent.name,f.parent.name,f.relative_to(base).as_posix()) for f in sorted(base.glob('*/*/*.jpg'))]
    with closing(connect()) as con:
        return list(con.execute("SELECT label,pack,key FROM photos ORDER BY label,pack,key"))


def picture(mode,key):
    if mode in ('demo','real'):
        base=ROOT/mode
        if key not in {r[2] for r in records(mode)}:
            raise ValueError("Demo file missing.")
        if mode=='demo' and not DEMO.is_dir():
            with ZipFile(ROOT/'demo.zip') as archive:
                return archive.read('demo/'+key)
        return (base/key).read_bytes()
    with closing(connect()) as con:
        row=con.execute("SELECT picture FROM photos WHERE key=?",(key,)).fetchone()
    if not row:
        raise ValueError("No such photo.")
    return row[0]


def remove(key):
    with closing(connect()) as con,con:
        con.execute('DELETE FROM photos WHERE key=?',(key,))


def fingerprint(rows):
    return hashlib.sha256(repr(rows).encode()).hexdigest()


def catalog(rows):
    labels={}
    for name,pack,key in rows:
        labels.setdefault(name,{}).setdefault(pack,[]).append(key)
    return labels


def practice(rows,mode):
    return mode=='custom' and any('unassigned' in g or len(g)<3 or min(map(len,g.values()))<5 for g in catalog(rows).values())

def protocol(rows,mode):
    if mode=='real':
        return 'Camera split. Validation uses Samsung A30s and test uses Samsung A50. The same boxes may occur in multiple splits.'
    if practice(rows,mode):
        return 'Practice split. Photos of the same box may overlap across sets. Scores may be optimistic.'
    return 'Grouped split. Each pack ID within a label stays in one set.'


def split(rows,seed=45,mode='demo'):
    groups=catalog(rows)
    if len(groups)<2:
        raise ValueError("Add at least two different package labels.")
    if len(rows)>5000:
        raise ValueError("This CPU edition supports up to 5,000 photos.")
    rng=random.Random(seed)
    parts=[[],[],[]]
    if mode=='real':
        for row in rows:
            parts[{'samsung_a30':1,'samsung_a50':2}.get(row[1],0)].append(row)
        if any({r[0] for r in part}!=set(groups) for part in parts):
            raise ValueError('Incomplete camera groups. Extract the full ZIP again.')
        return parts
    if practice(rows,mode):
        for label in groups:
            photos=[r for r in rows if r[0]==label]
            if len(photos)<5:
                raise ValueError(f'{label} needs {5-len(photos)} more distinct photos to reach 5.')
            rng.shuffle(photos)
            n=max(1,round(.2*len(photos)))
            for part,items in zip(parts,[photos[2*n:],photos[n:2*n],photos[:n]]):
                part.extend(items)
        return parts
    for label,packs in groups.items():
        if len(packs)<3 or min(map(len,packs.values()))<5:
            raise ValueError(f"{label} needs at least 3 pack IDs and 5 different photos for each ID.")
        ids=sorted(packs)
        rng.shuffle(ids)
        count=max(1,round(.2*len(ids)))
        for idx,pack in enumerate(ids):
            target=2 if idx<count else 1 if idx<2*count else 0
            parts[target].extend((label,pack,k) for k in packs[pack])
    return parts
