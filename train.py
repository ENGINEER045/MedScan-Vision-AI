"""CPU training, model selection on validation, and held-out evaluation."""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL","2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS","3")
os.environ.setdefault("TF_NUM_INTEROP_THREADS","1")
import time
import argparse,json,shutil,zipfile,tempfile
from pathlib import Path
import numpy as np
from sklearn.metrics import classification_report,confusion_matrix,f1_score
from dataset import protocol,ROOT,HOME,SIZE,split,records,feature,picture,decode,fingerprint

WEIGHTS='https://storage.googleapis.com/tensorflow/keras-applications/mobilenet_v2/mobilenet_v2_weights_tf_dim_ordering_tf_kernels_0.35_96_no_top.h5'
DIGEST='0fafa66a891086408fdeb082ae06e6600daf3266cc642e4f5154d5ba3babe3d1'


def network(tf,count,mobile):
    k=tf.keras
    L=k.layers
    inp=k.Input((SIZE,SIZE,3),name='rgb')
    if mobile:
        path=k.utils.get_file('medscan_035_96_weights.h5',WEIGHTS,file_hash=DIGEST)
        base=k.applications.MobileNetV2(input_shape=(SIZE,SIZE,3),alpha=.35,include_top=False,
                                        pooling='avg',weights=path)
        base.trainable=False
        x=base(L.Rescaling(2.,offset=-1.)(inp),training=False)
        x=L.Dropout(.15)(x)
    else:
        x=inp
        for width in [16,32,48]:
            x=L.Conv2D(width,3,strides=2,activation='relu',padding='same')(x)
            x=L.MaxPooling2D(2)(x)
        x=L.Flatten()(x)
        x=L.Dense(48,activation='relu')(x)
        x=L.Dropout(.15)(x)
    model=k.Model(inp,L.Dense(count,activation='softmax')(x))
    model.compile(optimizer=k.optimizers.Adam(.002),loss='sparse_categorical_crossentropy')
    return model


def predict(model,x):
    return np.concatenate([model(x[i:i+32],training=False).numpy() for i in range(0,len(x),32)])


def stats(y,p):
    return dict(loss=float(-np.log(np.maximum(1e-8,p[np.arange(len(y)),y])).mean()),
                accuracy=float((p.argmax(1)==y).mean()),f1=float(f1_score(y,p.argmax(1),average='macro',zero_division=0)))


def export_lite(tf,model,path,x):
    from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2
    fn=tf.function(lambda t:model(t,training=False)).get_concrete_function(
        tf.TensorSpec([1,SIZE,SIZE,3],tf.float32))
    frozen=convert_variables_to_constants_v2(fn)
    blob=tf.lite.TFLiteConverter.from_concrete_functions([frozen]).convert()
    runner=tf.lite.Interpreter(model_content=blob,num_threads=2)
    runner.allocate_tensors()
    diffs=[]
    for sample in x[:8]:
        runner.set_tensor(runner.get_input_details()[0]['index'],sample[None])
        runner.invoke()
        pred=runner.get_tensor(runner.get_output_details()[0]['index'])
        diffs.append(float(np.abs(pred-model(sample[None],training=False).numpy()).max()))
    if max(diffs)>.002:
        raise RuntimeError('Mobile export did not pass numerical verification.')
    path.write_bytes(blob)
    return max(diffs)


def run(mode='custom',epochs=10,method='cnn',progress=print,output=None,live=None):
    rows=records(mode)
    parts=split(rows,mode=mode)
    labels=sorted(set(r[0] for r in rows))
    if not 2<=epochs<=50 or method not in ('cnn','mobile','both'):
        raise ValueError('Select 2–50 epochs and a supported architecture.')
    progress('Loading TensorFlow and preparing images')
    import tensorflow as tf
    tf.keras.utils.set_random_seed(45)
    rng=np.random.default_rng(45)
    def arrays(group):
        X=np.stack([feature(decode(picture(mode,r[2]))) for r in group])
        return X,np.array([labels.index(r[0]) for r in group],dtype=np.int32)
    (x,y),(v,vy),(test,ty)=map(arrays,parts)
    started=time.monotonic()
    candidates=[]
    best=None
    best_rank=(-1,-float('inf'))
    for mobile in ([False,True] if method=='both' else [method=='mobile']):
        name='MobileNetV2' if mobile else 'Custom CNN'
        progress('Preparing '+name+(' · ImageNet weights' if mobile else ''))
        net=network(tf,len(labels),mobile)
        history=[]
        local_rank=(-1,-float('inf'))
        transform=tf.keras.Sequential([tf.keras.layers.RandomRotation(.025,fill_mode='nearest'),
            tf.keras.layers.RandomZoom(.07,fill_mode='nearest'),tf.keras.layers.RandomContrast(.09),tf.keras.layers.RandomBrightness(.08,value_range=(0.,1.))])
        weights=len(y)/(len(labels)*np.bincount(y))
        for epoch in range(epochs):
            progress(f'{name} · epoch {epoch+1} of {epochs}')
            order=rng.permutation(len(x))
            for i in range(0,len(order),24):
                ids=order[i:i+24]
                batch=tf.clip_by_value(transform(x[ids],training=True),0.,1.)
                net.train_on_batch(batch,y[ids],sample_weight=weights[y[ids]].astype('float32'))
            val=stats(vy,predict(net,v))
            history.append(dict(train=stats(y,predict(net,x)),val=val))
            if live:
                completed=len(candidates)*epochs+epoch+1
                total=epochs*(2 if method=='both' else 1)
                live(dict(percent=round(98*completed/total),eta=round((time.monotonic()-started)*(total-completed)/completed),
                          name=name,history=history.copy()))
            rank=(val['f1'],-val['loss'])
            if rank>local_rank:
                local_rank=rank
                local_epoch=epoch+1
                selected=net.get_weights()
        candidates.append(dict(name=name,epoch=local_epoch,history=history))
        if local_rank>best_rank:
            net.set_weights(selected)
            best,best_rank,winner=net,local_rank,name
    progress('Evaluating held-out photos and verifying TensorFlow Lite')
    p=predict(best,test)
    result=stats(ty,p)
    result['matrix']=confusion_matrix(ty,p.argmax(1)).tolist()
    report=classification_report(ty,p.argmax(1),output_dict=True,zero_division=0)
    result['classes']=[report[str(i)] for i in range(len(labels))]
    dest=Path(output or HOME/'active')
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        folder=Path(tmp)
        best.save(folder/'package.keras')
        difference=export_lite(tf,best,folder/'package.tflite',test)
        details=dict(protocol=protocol(rows,mode),mode=mode,labels=labels,winner=winner,candidates=candidates,
                     test=result,sizes=list(map(len,parts)),fingerprint=fingerprint(rows),
                     input='RGB float32 [1,96,96,3], bilinear resize, divide by 255',
                     output='Softmax scores in labels.txt order. Visual matching only.',
                     max_lite_difference=difference)
        (folder/'report.json').write_text(json.dumps(details,indent=2),encoding='utf8')
        (folder/'labels.txt').write_text('\n'.join(labels)+'\n',encoding='utf8')
        with zipfile.ZipFile(folder/'mobile.zip','w',zipfile.ZIP_DEFLATED) as z:
            for f in ['package.tflite','report.json','labels.txt']:z.write(folder/f,f)
            for f in (ROOT/'mobile').glob('*'):z.write(f,f.name)
        dest.mkdir(exist_ok=True)
        for f in ['package.keras','package.tflite','labels.txt','mobile.zip','report.json']:
            os.replace(folder/f,dest/f)
    progress('Training complete')
    return details


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--real',action='store_true')
    parser.add_argument('--demo',action='store_true')
    parser.add_argument('--method',choices=['cnn','mobile','both'],default='cnn')
    parser.add_argument('--epochs',type=int,default=10)
    args=parser.parse_args()
    print(run('real' if args.real else 'demo' if args.demo else 'custom',args.epochs,args.method)['test'])
