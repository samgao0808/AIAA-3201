"""Compose video frames on the preserved HKUST(GZ) template backgrounds."""
from pathlib import Path
import json
import csv
import io
from PIL import Image, ImageDraw, ImageFont
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
ASSETS=ROOT/'assets/video-hkustgz'
OUT=ROOT/'tmp/video-hkustgz'
BLUE='#003366'; GOLD='#9b7b39'; TEXT='#30343a'; GRAY='#686c72'
METHODS=['COLMAP','vggt','vggt-omega','da3-base']
LABELS=['COLMAP','VGGT','VGGT-Ω','DA3-BASE']
COLORS=[BLUE,'#a5afb8',GOLD,'#6b97b5']
TITLES=['Generative Sparse-View 3D Reconstruction','From photographs to a 3D scene','A controlled comparison across three scenes','Ω improves the indoor reconstruction','Performance varies across scenes','Quality, memory and waiting time','Full and sparse reconstruction','Why more photographs can bring limited gains','Next: two generation–reconstruction rounds']
P1=list(csv.DictReader((ROOT/'results/part1_four_methods_64_all/part1_table.csv').open()))
P2=list(csv.DictReader((ROOT/'results/part2_full_sparse_clean_v1/part2_table.csv').open()))
FONT={}

def font(size,bold=False):
    key=(size,bold)
    if key not in FONT:FONT[key]=ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf' if bold else 'C:/Windows/Fonts/arial.ttf',size)
    return FONT[key]

def text(d,x,y,s,size=38,color=TEXT,bold=False):
    d.text((x,y),s,font=font(size,bold),fill=color)

def paragraph(d,x,y,s,width,size=36,color=TEXT,bold=False,leading=1.3):
    current=''
    for word in s.split():
        candidate=(current+' '+word).strip()
        if current and d.textlength(candidate,font=font(size,bold))>width:
            text(d,x,y,current,size,color,bold);y+=int(size*leading);current=word
        else:current=candidate
    if current:text(d,x,y,current,size,color,bold);y+=int(size*leading)
    return y

def put(im,picture,box):
    x,y,w,h=box
    if isinstance(picture,(str,Path)):picture=Image.open(picture)
    picture=picture.convert('RGB')
    scale=min(w/picture.width,h/picture.height)
    picture=picture.resize((round(picture.width*scale),round(picture.height*scale)),Image.Resampling.LANCZOS)
    im.paste(picture,(x+(w-picture.width)//2,y+(h-picture.height)//2))

def result_image(scene,row,col,part=1):
    folder='part1_four_methods_64_all' if part==1 else 'part2_full_sparse_clean_v1'
    im=Image.open(ROOT/f'results/{folder}/{scene}_same_views.png')
    rh=im.height//(5 if part==1 else 3);cw=im.width//3
    return im.crop((col*cw,row*rh+23,(col+1)*cw,(row+1)*rh))

def plot_image(fig):
    buf=io.BytesIO();fig.savefig(buf,format='png',dpi=120,facecolor='white');plt.close(fig);buf.seek(0)
    return Image.open(buf).copy()

def charts():
    ASSETS.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'Arial','font.size':19,'text.color':TEXT,'axes.labelcolor':GRAY,'xtick.color':GRAY,'ytick.color':TEXT})
    fig,axes=plt.subplots(1,3,figsize=(17.8,5.4),layout='constrained')
    for ax,scene,title in zip(axes,['Re10k-1','Waymo-405841','Dl3dv-2'],['Re10k-1 · indoor','Waymo-405841','Dl3dv-2 · outdoor']):
        vals=[float(next(r for r in P1 if r['scene']==scene and r['initialization']==m)['psnr']) for m in METHODS]
        ax.barh(np.arange(4),vals,color=COLORS,height=.56);ax.invert_yaxis();ax.set_yticks(np.arange(4),LABELS)
        ax.set_xlim(0,30);ax.set_xlabel('PSNR (dB)');ax.set_title(title,fontweight='bold',color=BLUE,pad=25)
        ax.spines[['top','right','left']].set_visible(False);ax.spines['bottom'].set_color('#ccd1d6');ax.tick_params(axis='y',length=0)
        for i,v in enumerate(vals):ax.text(v+.5,i,f'{v:.2f}',va='center',fontsize=18)
    plot_image(fig).save(ASSETS/'psnr.png')
    fig,ax=plt.subplots(figsize=(10.8,5.4),layout='constrained')
    lows=[8.47,9.11,3.41];highs=[9.69,9.13,4.76]
    for i,(lo,hi,c) in enumerate(zip(lows,highs,COLORS[1:])):
        ax.hlines(i,lo,hi,color=c,linewidth=12);ax.scatter([lo,hi],[i,i],s=130,color=c,zorder=3)
        ax.text(hi+.35,i,f'{lo:.2f}–{hi:.2f}',va='center',fontsize=20)
    ax.set_xlim(0,12);ax.set_ylim(2.6,-.6);ax.set_yticks(range(3),LABELS[1:]);ax.set_xlabel('Peak allocated GPU memory (GiB)')
    ax.axvline(8,color=GRAY,linestyle='--',linewidth=1.5);ax.text(7.9,2.5,'8 GiB',ha='right',fontsize=16,color=GRAY)
    ax.spines[['top','right','left']].set_visible(False);ax.tick_params(axis='y',length=0)
    plot_image(fig).save(ASSETS/'memory.png')
    fig,ax=plt.subplots(figsize=(10.3,5.5),layout='constrained')
    for i,scene in enumerate(['Re10k-1','Waymo-405841','Dl3dv-2']):
        full=float(next(r for r in P2 if r['scene']==scene and r['mode']=='full')['psnr']);sparse=float(next(r for r in P2 if r['scene']==scene and r['mode']=='sparse')['psnr'])
        for off,val,c,label in [(-.18,full,BLUE,'Full'),(.18,sparse,GOLD,'Sparse')]:
            ax.barh(i+off,val,height=.29,color=c,label=label if i==0 else None);ax.text(val+.35,i+off,f'{val:.2f}',va='center',fontsize=19)
    ax.invert_yaxis();ax.set_yticks(range(3),['Re10k-1','Waymo','Dl3dv-2']);ax.set_xlim(0,27);ax.set_xlabel('Held-out PSNR (dB)');ax.legend(frameon=False,loc='lower center',bbox_to_anchor=(.5,1.02),ncol=2)
    ax.spines[['top','right','left']].set_visible(False);ax.tick_params(axis='y',length=0)
    plot_image(fig).save(ASSETS/'sparse.png')

def frame(index,phase=1):
    im=Image.open(ASSETS/('cover.png' if index==0 else 'content.png')).convert('RGB');d=ImageDraw.Draw(im)
    if index==0:
        text(d,120,265,'Generative Sparse-View',84,BLUE,True)
        text(d,120,370,'3D Reconstruction',84,BLUE,True)
        text(d,125,510,'Initialization and sparse observations',44,GOLD)
        text(d,125,610,'AIAA3201  Project 4',38,TEXT)
        text(d,125,670,'Xingjian LI   /   Xiangnan GAO',38,TEXT)
        text(d,125,730,'Progress presentation   November 2026',30,GRAY)
        return im
    title=TITLES[index];size=54
    while d.textlength(title,font=font(size,True))>1370:size-=2
    text(d,80,65,title,size,BLUE,True)
    if index==1:
        text(d,90,230,'The reconstruction pipeline',44,BLUE,True)
        for j,(title,desc) in enumerate([('1   Estimate cameras and geometry','Locate the photographs and the scene structure.'),('2   Optimize a Gaussian scene','Adjust colored ellipsoids to explain the images.'),('3   Render a new viewpoint','Compare the rendered image with a held-out photo.')]):
            y=325+j*160;text(d,90,y,title,38,GOLD,True);paragraph(d,135,y+58,desc,850,32,TEXT)
        put(im,result_image('Re10k-1',3,1),(1090,245,650,490))
        text(d,1120,755,'Actual Ω + 3DGS reconstruction',30,BLUE)
        text(d,90,840,'Initializations: COLMAP, VGGT, VGGT-Ω; DA3-BASE as an extension.',32,BLUE)
    elif index==2:
        for j,(scene,desc,n) in enumerate([('Re10k-1','Indoor room',35),('Waymo-405841','Outdoor street',25),('Dl3dv-2','Outdoor scene',39)]):
            x=85+j*610;put(im,result_image(scene,0,1),(x,225,540,325));text(d,x+20,570,scene,38,BLUE,True);text(d,x+20,625,f'{desc}; {n} held-out images',30,GRAY)
        for j,(num,desc) in enumerate([('64','training images per method'),('2,000','optimization steps'),('12','initialization experiments')]):
            x=105+j*610;text(d,x,720,num,64,GOLD,True);text(d,x,802,desc,30,TEXT)
        text(d,105,875,'PSNR and SSIM: higher is better. LPIPS: lower is better.',28,GRAY)
    elif index==3:
        for j,(row,title) in enumerate([(0,'Reference'),(1,'COLMAP'),(3,'VGGT-Ω')]):
            x=85+j*610;text(d,x+20,230,title,38,BLUE if row!=3 else GOLD,True);put(im,result_image('Re10k-1',row,phase),(x,300,540,450))
        text(d,105,795,'PSNR: 13.90 dB with COLMAP; 18.46 dB with Ω.',42,BLUE,True)
        text(d,105,864,'Ω improves all three metrics on 35/35 test views versus COLMAP and VGGT.',30,GRAY)
    elif index==4:
        put(im,ASSETS/'psnr.png',(75,225,1770,560))
        text(d,100,810,'Waymo has different metric winners',38,BLUE,True)
        text(d,100,870,'PSNR: COLMAP     SSIM: VGGT     LPIPS: Ω',34,GOLD)
    elif index==5:
        put(im,ASSETS/'memory.png',(75,235,1120,565))
        text(d,1300,300,'About 1 minute',50,BLUE,True);text(d,1300,365,'per Ω GPU job',34,TEXT)
        text(d,1300,490,'11–13 minutes',50,GOLD,True);text(d,1300,555,'waiting for a GPU',34,TEXT)
        paragraph(d,100,830,'Measured with model-specific resizing. On Waymo, Ω uses 512×336 pixels; VGGT and DA3 use 420×280.',1720,30,GRAY)
    elif index==6:
        text(d,100,240,'Same i3dgs configuration',42,BLUE,True)
        text(d,100,305,'No supplied camera poses',34,GRAY)
        text(d,100,410,'Scene',32,GRAY,True);text(d,430,410,'Full / sparse images',32,GRAY,True)
        for j,(scene,counts) in enumerate([('Re10k-1','142 / 7'),('Waymo','174 / 20'),('Dl3dv-2','267 / 11')]):
            y=480+j*100;text(d,100,y,scene,38,BLUE);text(d,460,y,counts,40,GOLD,True)
        put(im,ASSETS/'sparse.png',(870,230,970,600))
        text(d,100,845,'Required sparse intervals: 1/30, 1/10 and 1/30. Test content excluded.',32,GRAY)
    elif index==7:
        for j,(row,title) in enumerate([(0,'Reference'),(1,'Full input'),(2,'Sparse input')]):
            x=85+j*610;text(d,x+20,230,title,38,BLUE,True);put(im,result_image('Re10k-1',row,0,2),(x,300,540,430))
        text(d,105,785,'142 input images, only 6 keyframes',44,BLUE,True)
        text(d,105,850,'The full run initializes at the sequence end. Early viewpoints remain difficult.',32,GRAY)
    elif index==8:
        for j,(step,desc) in enumerate([('Select poorly covered views','Find where observations are missing.'),('Generate or restore observations','Check consistency with the current scene.'),('Reconstruct and evaluate again','Repeat for at least two rounds.')]):
            y=240+j*165;text(d,100,y,str(j+1).zfill(2),54,GOLD,True);text(d,220,y,step,44,BLUE,True);text(d,220,y+65,desc,34,TEXT)
        text(d,100,770,'Completed: 12 initialization runs and 6 full / sparse runs.',36,BLUE,True)
        text(d,100,840,'COLMAP; 3DGS (2023); VGGT (2025); VGGT-Ω (2026); DA3 (2025); i3dgs (2026).',26,GRAY)
        text(d,100,888,'Production assisted by Codex. Synthetic narration: Qwen3-TTS.',24,GRAY)
    text(d,90,936,'AIAA3201   Project 4',22,GRAY)
    text(d,1785,936,f'{index+1} / 9',22,GRAY)
    return im

if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True);charts()
    for i in range(9):
        for phase in range(3):frame(i,phase).save(OUT/f'scene-{i:02d}-{phase}.png')
    print('27 template-based frames ready')
