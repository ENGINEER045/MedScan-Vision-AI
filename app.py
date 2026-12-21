"""MedScan Vision • one computer, one active training job."""
import json
import threading,shutil,datetime
import re
import webbrowser
import socket
import traceback
from typing import Literal
import numpy as np
import uvicorn
from fastapi import FastAPI,File,UploadFile,Form,HTTPException,Request
from fastapi.responses import FileResponse,JSONResponse,Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from dataset import ROOT, HOME, add, remove, records, catalog, picture, split, feature, decode, fingerprint, protocol
from train import run

app=FastAPI(title='MedScan Vision',description='Local educational package recognition. No clinical or authenticity decisions.')
app.add_middleware(TrustedHostMiddleware,allowed_hosts=['127.0.0.1','localhost','testserver'])
app.mount('/static',StaticFiles(directory=ROOT/'static'),name='static')
Mode=Literal['demo','custom','real']
Model=str
job={'running':False,'message':'Ready to train'}
lock=threading.RLock()
ocr_engine=None
runners={}


@app.middleware('http')
async def local(request:Request,call_next):
    if request.method!='GET' and request.headers.get('X-MedScan')!='local':
        return JSONResponse({'detail':'Send X-MedScan: local.'},status_code=403)
    if int(request.headers.get('content-length') or 0)>13*1024**2:
        return JSONResponse({'detail':'Use an image below 12 MB.'},status_code=413)
    response=await call_next(request)
    response.headers['Cache-Control']='no-store'
    return response


@app.exception_handler(ValueError)
async def validation(request,exc):
    return JSONResponse({'detail':str(exc)},status_code=400)


@app.get('/')
def index():
    return FileResponse(ROOT/'static/index.html')


def folder(which):
    if which=='real':return ROOT/'pretrained'
    if which=='starter':return ROOT/'starter'
    if which=='latest':return HOME/'active'
    if re.fullmatch(r'[0-9]{8}-[0-9]{6}-[0-9]{6}',which):return HOME/'runs'/which
    raise HTTPException(404,'Model missing.')


def metadata(which):
    path=folder(which)/'report.json'
    if not path.is_file():
        raise HTTPException(404,'Train a model first.')
    return json.loads(path.read_text(encoding='utf8'))


@app.get('/api/status')
def status():
    with lock:
        return {**job,'runs':sorted([p.parent.name for p in (HOME/'runs').glob('*/report.json')],reverse=True),'latest':(folder('latest')/'report.json').exists()}


@app.get('/api/catalog')
def dataset(mode:Mode):
    rows=records(mode)
    try:
        parts=split(rows,mode=mode)
        reason=''
    except ValueError as exc:
        reason=str(exc)
    return {'classes':catalog(rows),'count':len(rows),'reason':reason,'protocol':protocol(rows,mode)}


@app.get('/api/image')
def photo(mode:Mode,key:str):
    return Response(picture(mode,key),media_type='image/jpeg')


@app.get('/api/example/{i}')
def example(i:int):
    if not 0<=i<4:
        raise HTTPException(404)
    return FileResponse(ROOT/'examples'/f'{i}.jpg')


@app.post('/api/photos')
def upload(label:str=Form(...),pack:str=Form('unassigned'),image:UploadFile=File(...)):
    with lock:
        if job['running']:
            raise HTTPException(409,'Please wait for training to finish.')
        return {'key':add(label,pack,image.file.read(12*1024**2+1))}


@app.delete('/api/photos/{key}')
def delete(key:str):
    with lock:
        if job['running']:
            raise HTTPException(409,'Please wait for training to finish.')
        remove(key)
    return {'ok':True}


def worker(mode,epochs,method):
    def update(message):
        with lock:
            job['message']=message
        print(message,flush=True)
    try:
        def trace(values):
            with lock:job.update(values)
        metrics=run(mode,epochs,method,update,live=trace)
        stamp=datetime.datetime.now().strftime('%Y%m%d-%H%M%S-%f')
        shutil.copytree(folder('latest'),folder(stamp))
        with lock:
            runners.pop('latest',None)
            job.update(running=False,percent=100,eta=0,message=metrics['winner']+' saved',done=True)
    except Exception as exc:
        traceback.print_exc()
        with lock:
            job.update(running=False,done=False,message=f'Training stopped. {str(exc)[:240]} Try Custom CNN for offline training.')


@app.post('/api/train')
def start(mode:Mode,epochs:int=10,method:Literal['cnn','both','mobile']='cnn'):
    with lock:
        if job['running']:
            raise HTTPException(409,'Training in progress.')
        if not 2<=epochs<=50:
            raise ValueError('Use 2 to 50 epochs.')
        split(records(mode),mode=mode)
        job.clear()
        job.update(running=True,done=False,message='Starting training')
        threading.Thread(target=worker,args=(mode,epochs,method),daemon=True).start()
    return status()


def available(which):
    if which=='latest' and job['running']:
        raise HTTPException(409,'Wait for training to finish or select the starter model.')


@app.get('/api/report')
def report(model:Model='starter'):
    with lock:
        available(model)
        m=metadata(model)
        m['changed']=fingerprint(records(m['mode']))!=m['fingerprint']
        return m


@app.get('/api/export')
def export(model:Model,kind:Literal['mobile.zip','package.keras','report.json','package.tflite']):
    with lock:
        available(model)
        metadata(model)
        return FileResponse(folder(model)/kind,filename=kind)


def read_text(im):
    global ocr_engine
    if ocr_engine is None:
        import onnxruntime
        onnxruntime.disable_telemetry_events()
        from rapidocr_onnxruntime import RapidOCR
        ocr_engine=RapidOCR(intra_op_num_threads=2,inter_op_num_threads=1)
    found,_=ocr_engine(np.asarray(im)[:,:,::-1].copy())
    return [{'text':r[1],'box':r[0]} for r in (found or []) if float(r[2])>=.55]


def assess(labels,scores,text,threshold):
    order=np.argsort(-scores)
    top=[dict(label=labels[i],score=float(scores[i])) for i in order[:3]]
    # Match a whole printed label, tolerating missing spaces while retaining decimal points.
    def normalize(s):
        return re.sub(r'[^\w.%/]+',' ',s.casefold()).strip()
    words=normalize(text)
    def present(name):
        compact=normalize(name).replace(' ','')
        if not compact:
            return False
        pattern=r'(?<![\w.])'+r' *'.join(map(re.escape,compact))+r'(?![\w.])'
        return bool(re.search(pattern,words))
    supported=[name for name in labels if present(name)]
    brands='Adol Augmentin Brufen Catafast Cataflam Claritine Flagyl Glucophage Motilium Zyrtec Panadol Disprin Ponstan Risek Calpol Rigix Arinac Surbex-Z Ventolin'.split()+['CAC-1000 Plus','Panadol Extra']
    mentions=[b for b in brands if present(b)]
    if 'Panadol Extra' in mentions and 'Panadol' in mentions:mentions.remove('Panadol')
    other=[b for b in mentions if not any(normalize(b) in normalize(label) for label in labels)]
    reason='Text and visual candidate agree. Review the original label.'
    ok=False
    if other:
        reason='Text only · '+', '.join(other)+'. Outside this visual model.'
    elif scores[order[0]]<threshold or scores[order[0]]-scores[order[1]]<.15:
        reason='Low or ambiguous visual score. Try a clearer photo.'
    elif not words:
        reason='No readable text. Use a well-lit front view.'
    elif supported!=[top[0]['label']]:
        reason='The full label was not uniquely supported by the printed text.'
    else:
        ok=True
    return {'mentions':mentions,'candidate':top[0]['label'] if ok else None,'reason':reason,'top':top}


@app.post('/api/predict')
def predict(image:UploadFile=File(...),model:Model='starter',threshold:float=.75,ocr:bool=True):
    if not .5<=threshold<=1:
        raise ValueError('Threshold must be 0.5 to 1.')
    im=decode(image.file.read(12*1024**2+1))
    with lock:
        available(model)
        m=metadata(model)
        if model not in runners:
            import tensorflow as tf
            runner=tf.lite.Interpreter(model_content=(folder(model)/'package.tflite').read_bytes(),num_threads=2)
            runner.allocate_tensors()
            runners[model]=runner
        runner=runners[model]
        runner.set_tensor(runner.get_input_details()[0]['index'],feature(im)[None])
        runner.invoke()
        scores=runner.get_tensor(runner.get_output_details()[0]['index'])[0]
        warning=''
        try:
            found=read_text(im) if ocr else []
        except Exception:
            traceback.print_exc()
            found=[]
            warning='OCR failed. Check the Python terminal.'
    result=assess(m['labels'],scores,' '.join(r['text'] for r in found),threshold)
    if not ocr:
        result['reason']='Visual ranking only. Turn on OCR to compare printed text.'
    return dict(**result,ocr=found,size=list(im.size),mode=m['mode'],warning=warning,
                changed=fingerprint(records(m['mode']))!=m['fingerprint'])


if __name__=='__main__':
    sock=socket.socket()
    sock.bind(('127.0.0.1',0))
    url='http://127.0.0.1:'+str(sock.getsockname()[1])+'/'
    print('Open',url,' | Press Ctrl+C to stop.',flush=True)
    threading.Timer(1,webbrowser.open,args=[url]).start()
    uvicorn.Server(uvicorn.Config(app,log_level='warning')).run(sockets=[sock])
