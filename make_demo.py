"""Draw fictional label patterns for a reproducible, nonclinical pipeline test."""
from PIL import Image, ImageDraw,ImageFont,ImageEnhance,ImageFilter
from pathlib import Path
import random
from dataset import ROOT,DEMO

names=['Aster Demo','Coral Demo','Lumen Demo','Violet Demo']
colors=['#008779','#ed673c','#2563bd','#803fc6']
def font(size):
    for name in ['DejaVuSans-Bold.ttf','arialbd.ttf']:
        try:return ImageFont.truetype(name,size)
        except OSError:pass
    return ImageFont.load_default(size=size)


def render(i,group,shot):
    rng=random.Random(2386+i*500+group*30+shot)
    color=colors[i]
    base=Image.new('RGB',(480,360),tuple(rng.randint(175,246) for _ in range(3)))
    box=Image.new('RGB',(400,220),'#fafafa')
    d=ImageDraw.Draw(box)
    d.rectangle((0,0,399,15),fill=color)
    if i==0:
        d.polygon([(0,185),(400,110),(400,220),(0,220)],fill=color)
    elif i==1:
        d.ellipse((180,92,470,335),fill=color)
        d.rectangle((0,187,399,220),fill=color)
    elif i==2:
        d.rectangle((0,128,399,219),fill=color)
        for x in range(216,399,25):d.line((x,128,x-45,220),fill='white',width=3)
    else:
        d.polygon([(0,145),(210,190),(400,105),(400,220),(0,220)],fill=color)
    d.text((18,34),names[i],font=font(43),fill='#172438')
    d.text((20,94),'SIMULATION ONLY',font=font(17),fill='#20334d')
    d.text((19,190),'SAMPLE   /   %02d'%group,font=font(15),fill='white')
    d.rounded_rectangle((344,35,378,70),8,fill=color)
    d.line((352,52,370,52),fill='white',width=4)
    d.line((361,43,361,61),fill='white',width=4)
    scale=rng.uniform(.77,1.03)
    box=box.resize((int(scale*400),int(scale*220))).convert('RGBA').rotate(rng.uniform(-10,10),expand=True,resample=Image.Resampling.BICUBIC)
    x=(480-box.width)//2+rng.randint(-16,16)
    y=(360-box.height)//2+rng.randint(-16,16)
    base.paste(box,(x,y),box)
    return ImageEnhance.Brightness(base).enhance(rng.uniform(.81,1.12)).filter(ImageFilter.GaussianBlur(rng.uniform(0,.6)))


if __name__=='__main__':
    for i,name in enumerate(names):
        for group in range(1,7):
            folder=DEMO/name/str(group)
            folder.mkdir(parents=True,exist_ok=True)
            for shot in range(10):
                render(i,group,shot).save(folder/f'{shot}.jpg',quality=85)
        render(i,9,25).save(ROOT/'examples'/f'{i}.jpg',quality=95)
