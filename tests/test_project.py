import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import dataset as ds
from app import assess,metadata
from PIL import Image
from io import BytesIO
import zipfile


class Tests(unittest.TestCase):
    def test_split_isolation(self):
        parts=ds.split(ds.records('demo'))
        self.assertEqual([len(p) for p in parts],[160,40,40])
        ids=[{(label,pack) for label,pack,key in p} for p in parts]
        for i in range(3):
            for j in range(i):
                self.assertFalse(ids[i] & ids[j])

    def test_minimum_groups(self):
        with self.assertRaises(ValueError):
            ds.split(ds.records('demo')[:10])

    def test_duplicate(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(ds,'HOME',Path(tmp)):
            data=(ds.ROOT/'examples/0.jpg').read_bytes()
            key=ds.add('Demo A','p1',data)
            with self.assertRaises(ValueError):
                ds.add('Demo B','p2',data)
            ds.remove(key)
            self.assertFalse(ds.records('custom'))

    def test_photo(self):
        with self.assertRaises(ValueError):
            ds.decode(b'not a photo')
        raw=BytesIO()
        Image.new('RGB',(200,100),'white').save(raw,'PNG')
        x=ds.feature(ds.decode(raw.getvalue()))
        self.assertEqual(x.shape,(96,96,3))
        self.assertEqual(x.dtype,np.float32)
        self.assertEqual(x.max(),1)

    def test_ambiguity(self):
        def check(text,scores=(.97,.03)):
            return assess(['Demo A 5mg','Demo B'],np.array(scores),text,.75)['candidate']
        self.assertIsNone(check('Demo A 5 mg',(.51,.49)))
        self.assertIsNone(check('Demo A 5 mg Demo B'))
        self.assertIsNone(check('Demo A 0.5 mg'))
        self.assertIsNone(check('Demo B'))
        self.assertIsNone(check(''))
        self.assertEqual(check('DemoA 5 mg'),'Demo A 5mg')

    def test_export(self):
        report=metadata('starter')
        self.assertEqual(report['fingerprint'],ds.fingerprint(ds.records('demo')))
        with zipfile.ZipFile(ds.ROOT/'starter/mobile.zip') as z:
            self.assertEqual(z.read('labels.txt').decode().splitlines(),report['labels'])
            self.assertIn('package_classifier.dart',z.namelist())
            self.assertIsNone(z.testzip())

    def test_lite_inference(self):
        import tensorflow as tf
        net=tf.lite.Interpreter(model_path=str(ds.ROOT/'starter/package.tflite'))
        net.allocate_tensors()
        for i in range(4):
            x=ds.feature(ds.decode((ds.ROOT/f'examples/{i}.jpg').read_bytes()))
            net.set_tensor(net.get_input_details()[0]['index'],x[None])
            net.invoke()
            out=net.get_tensor(net.get_output_details()[0]['index'])[0]
            self.assertEqual(out.argmax(),i)
            self.assertAlmostEqual(float(out.sum()),1.0,places=4)

    def test_quick(self):
        rows=[(label,'unassigned',label+str(i)) for label in ['AA','BB'] for i in range(5)]
        parts=ds.split(rows,mode='custom')
        self.assertEqual(list(map(len,parts)),[6,2,2])
        self.assertEqual(sorted(sum(parts,[])),sorted(rows))
        with self.assertRaises(ValueError):
            ds.split(rows[:-1],mode='custom')

    def test_text_only(self):
        r=assess(['Adol','Brufen'],np.array([.96,.04]),'Panadol Extra Adol',.75)
        self.assertIsNone(r['candidate'])
        self.assertIn('Panadol Extra',r['reason'])

    def test_camera_split(self):
        import hashlib,csv
        rows=ds.records('real')
        self.assertEqual(len(rows),260)
        parts=ds.split(rows,mode='real')
        self.assertEqual(list(map(len,parts)),[140,60,60])
        self.assertEqual(sum(len({r[1] for r in p}) for p in parts),6)
        report=metadata('real')
        self.assertEqual(report['fingerprint'],ds.fingerprint(rows))
        self.assertEqual(report['labels'],sorted(ds.catalog(rows)))
        with open(ds.ROOT/'real/manifest.csv') as f:
            manifest=list(csv.DictReader(f))
        self.assertEqual(len(set(r['jpeg_sha256'] for r in manifest)),260)
        for r in manifest:
            self.assertEqual(hashlib.sha256((ds.ROOT/'real'/r['file']).read_bytes()).hexdigest(),r['jpeg_sha256'])

    def test_replay(self):
        import tensorflow as tf
        m=metadata('real')
        model=tf.lite.Interpreter(model_content=(ds.ROOT/'pretrained/package.tflite').read_bytes())
        model.allocate_tensors()
        matrix=np.zeros((10,10),dtype=int)
        for label,_,key in ds.split(ds.records('real'),mode='real')[2]:
            x=ds.feature(ds.decode(ds.picture('real',key)))
            model.set_tensor(model.get_input_details()[0]['index'],x[None])
            model.invoke()
            out=model.get_tensor(model.get_output_details()[0]['index'])[0]
            matrix[m['labels'].index(label),out.argmax()]+=1
        self.assertEqual(matrix.tolist(),m['test']['matrix'])
