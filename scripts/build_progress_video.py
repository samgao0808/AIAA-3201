"""Build a four-minute narrated presentation from verified experiment artifacts."""
from pathlib import Path
import asyncio
import csv
import json
import math
import re
import subprocess
import sys
import wave
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tmp/video-deps'))
OUT = ROOT / 'output/video'
WORK = ROOT / 'tmp/video'
STORY = json.loads((ROOT / 'docs/video_storyboard.json').read_text(encoding='utf-8'))
W, H = 1920, 1080
BG, CARD, INK, MUTED = '#0b1524', '#152438', '#f1f5fa', '#afbed0'
TEAL, GOLD, PURPLE = '#5de0cf', '#f5bd68', '#b7a3f0'
COLORS = {'COLMAP': GOLD, 'vggt': '#91a5bf', 'vggt-omega': TEAL, 'da3-base': PURPLE}
NAMES = {'COLMAP': 'COLMAP', 'vggt': 'VGGT', 'vggt-omega': 'VGGT-Ω', 'da3-base': 'DA3-BASE'}
FONTS = {}
for size in [20,22,24,26,28,30,32,34,36,38,40,44,48,52,56,60,64,72,80,88]:
    for bold in [False, True]:
        FONTS[size,bold] = ImageFont.truetype('C:/Windows/Fonts/segoeuib.ttf' if bold else 'C:/Windows/Fonts/segoeui.ttf',size)
P1 = list(csv.DictReader((ROOT/'results/part1_four_methods_64_all/part1_table.csv').open()))
P2 = list(csv.DictReader((ROOT/'results/part2_full_sparse_clean_v1/part2_table.csv').open()))

def run(args):
    subprocess.run(args, check=True, stdout=subprocess.DEVNULL)

def duration(path):
    return float(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','default=nw=1:nk=1',str(path)],text=True).strip())

def text(draw,xy,value,size=36,color=INK,bold=False):
    draw.text(xy,str(value),font=FONTS[size,bold],fill=color)

def wrap(draw,xy,value,width,size=34,color=MUTED,bold=False,leading=1.35):
    x,y=xy; line=''
    for word in value.split():
        candidate=(line+' '+word).strip()
        if draw.textlength(candidate,font=FONTS[size,bold])>width and line:
            text(draw,(x,y),line,size,color,bold); y+=size*leading;line=word
        else: line=candidate
    if line: text(draw,(x,y),line,size,color,bold);y+=size*leading
    return y

def panel(draw,box,fill=CARD,outline=None):
    draw.rounded_rectangle(box,radius=22,fill=fill,outline=outline,width=3)

def asset(scene,method,column,part=1):
    folder='part1_four_methods_64_all' if part==1 else 'part2_full_sparse_clean_v1'
    im=Image.open(ROOT/f'results/{folder}/{scene}_same_views.png').convert('RGB')
    rows=5 if part==1 else 3; rh=im.height//rows; cw=im.width//3
    return im.crop((column*cw,method*rh+23,(column+1)*cw,(method+1)*rh))

def picture(canvas,img,box,fit='contain'):
    x,y,w,h=box
    scale=min(w/img.width,h/img.height) if fit=='contain' else max(w/img.width,h/img.height)
    resized=img.resize((round(img.width*scale),round(img.height*scale)),Image.Resampling.LANCZOS)
    if fit=='cover':
        left=(resized.width-w)//2;top=(resized.height-h)//2
        resized=resized.crop((left,top,left+w,top+h))
    canvas.paste(resized,(x+(w-resized.width)//2,y+(h-resized.height)//2))

def base(index):
    im=Image.new('RGB',(W,H),BG);d=ImageDraw.Draw(im)
    text(d,(72,35),'AIAA3201  /  PROJECT 4',24,TEAL,True)
    text(d,(1400,35),'PROGRESS PRESENTATION',22,MUTED)
    text(d,(72,100),STORY['scenes'][index]['title'],52,INK,True)
    d.line((72,177,1848,177),fill='#2b4057',width=2)
    text(d,(72,881),'Xingjian LI  ·  Xiangnan GAO',22,MUTED)
    text(d,(1695,881),f'{index+1:02d} / 09',22,MUTED)
    return im,d

def label(draw,xy,value,color=TEAL):
    text(draw,xy,value,28,color,True)

def render_scene(index,phase):
    im,d=base(index); sid=STORY['scenes'][index]['id']
    if sid=='question':
        text(d,(80,225),'FROM PHOTOS',72,INK,True)
        text(d,(80,315),'TO 3D SCENES',72,TEAL,True)
        wrap(d,(82,440),'Which starting point works best? What changes when observations become sparse?',720,40,INK)
        panel(d,(80,640,770,775))
        text(d,(108,665),'Part 1  Initialization',32,GOLD,True)
        text(d,(108,714),'Part 2  Full vs. sparse views',32,TEAL,True)
        picture(im,asset('Re10k-1',0,phase),(880,225,950,590))
        text(d,(1050,825),'Reference photographs from Re10k-1',26,MUTED)
    elif sid=='pipeline':
        steps=[('1','PHOTOGRAPHS','Multiple views of one scene'),('2','CAMERAS + GEOMETRY','Estimate where things are'),('3','GAUSSIAN SCENE','Optimize colored ellipsoids'),('4','UNSEEN VIEW','Render at a new position')]
        for j,(num,title,sub) in enumerate(steps):
            x=72+j*452;panel(d,(x,240,x+416,478),outline=TEAL if j==phase+1 else None)
            text(d,(x+26,264),num,52,TEAL,True);text(d,(x+26,340),title,26,INK,True)
            wrap(d,(x+26,395),sub,365,28,MUTED)
            if j<3:text(d,(x+425,320),'›',38,TEAL,True)
        panel(d,(72,535,1180,817));label(d,(104,560),'INITIALIZATION METHODS')
        text(d,(104,613),'COLMAP',36,GOLD,True);text(d,(380,615),'feature matching + geometry',32,INK)
        text(d,(104,676),'VGGT / Ω',36,TEAL,True);text(d,(380,678),'learned multi-view prediction',32,INK)
        text(d,(104,739),'DA3-BASE',36,PURPLE,True);text(d,(380,741),'additional compact-model comparison',30,INK)
        panel(d,(1210,535,1848,817));label(d,(1242,560),'3D GAUSSIAN SPLATTING')
        for j in range(13):
            x=1260+(j%5)*100;y=630+(j//5)*52
            d.ellipse((x,y,x+65,y+35),fill=[TEAL,GOLD,'#4c7792'][j%3])
        text(d,(1242,772),'Colored, semi-transparent ellipsoids',24,MUTED)
    elif sid=='protocol':
        scenes=[('Re10k-1','Indoor room',35),('Waymo-405841','Outdoor street',25),('Dl3dv-2','Outdoor garden',39)]
        for j,(name,title,count) in enumerate(scenes):
            x=72+j*600;picture(im,asset(name,0,1),(x,225,568,300))
            text(d,(x,540),name,36,INK,True);text(d,(x,592),f'{title}  ·  {count} held-out views',28,MUTED)
        text(d,(80,630),'PSNR ↑ pixel accuracy    ·    SSIM ↑ structure    ·    LPIPS ↓ perceptual distance',24,TEAL)
        panel(d,(72,675,1848,847))
        for j,(big,small) in enumerate([('64','training images / run'),('2,000','3DGS steps / run'),('12','initialization runs')]):
            x=108+j*590;text(d,(x,680),big,60,TEAL,True);text(d,(x,761),small,30,INK)
    elif sid=='indoor':
        for j,(row,name,color) in enumerate([(0,'Reference photograph',MUTED),(1,'COLMAP',GOLD),(3,'VGGT-Ω',TEAL)]):
            x=72+j*600;label(d,(x,212),name,color);picture(im,asset('Re10k-1',row,phase),(x,262,568,430))
        panel(d,(72,733,1848,845))
        text(d,(100,753),'PSNR',28,MUTED,True)
        text(d,(260,749),'COLMAP  13.90',36,GOLD,True)
        text(d,(700,749),'VGGT  10.77',36,COLORS['vggt'],True)
        text(d,(1110,749),'Ω  18.46 dB',40,TEAL,True)
        text(d,(100,804),'Ω improves all three metrics on 35 / 35 views vs. COLMAP and VGGT.',26,INK)
    elif sid=='across_scenes':
        for j,(scene,title) in enumerate([('Re10k-1','INDOOR ROOM'),('Waymo-405841','WAYMO STREET'),('Dl3dv-2','OUTDOOR GARDEN')]):
            x=72+j*600;panel(d,(x,225,x+568,727),outline=TEAL if j==phase else None)
            label(d,(x+24,248),title);text(d,(x+24,298),'PSNR (dB)  ·  higher is better',24,MUTED)
            for k,row in enumerate(v for v in P1 if v['scene']==scene):
                y=355+k*84; method=row['initialization'];value=float(row['psnr'])
                text(d,(x+24,y),NAMES[method],26,COLORS[method],True)
                d.rounded_rectangle((x+190,y+4,x+190+value/30*265,y+38),radius=5,fill=COLORS[method])
                text(d,(x+465,y),f'{value:.2f}',28,INK,True)
        text(d,(82,768),'Waymo metric winners:',32,INK,True)
        text(d,(82,818),'PSNR: COLMAP    |    SSIM: VGGT    |    LPIPS: Ω',32,TEAL,True)
    elif sid=='resources':
        label(d,(80,220),'PEAK ALLOCATED GPU MEMORY  ·  GiB')
        for j,(name,value,color,span) in enumerate([('VGGT',9.69,COLORS['vggt'],'8.47–9.69'),('VGGT-Ω',9.13,TEAL,'9.11–9.13'),('DA3-BASE',4.76,PURPLE,'3.41–4.76')]):
            y=300+j*145;text(d,(82,y),name,36,color,True)
            d.rounded_rectangle((340,y,340+value/12*740,y+60),radius=8,fill=color)
            text(d,(1120,y+5),span,40,INK,True)
        d.line((340+8/12*740,280,340+8/12*740,690),fill=GOLD,width=3)
        text(d,(340+8/12*740-60,700),'8 GiB',28,GOLD)
        panel(d,(1420,260,1848,720));text(d,(1452,295),'~1 min',60,TEAL,True)
        text(d,(1452,375),'GPU job runtime',28,INK)
        text(d,(1452,470),'11–13 min',48,GOLD,True)
        text(d,(1452,545),'GPU queue time',28,INK)
        wrap(d,(80,778),'Model-specific resizing. Waymo: Ω 512×336; VGGT / DA3 420×280. Memory ranges cover all three scenes.',1760,28,MUTED)
    elif sid=='sparse':
        label(d,(80,215),'SAME i3dgs CONFIGURATION  ·  NO SUPPLIED CAMERA POSES')
        text(d,(80,290),'Scene',30,MUTED,True);text(d,(460,290),'Full / sparse input',30,MUTED,True)
        for j,(scene,title) in enumerate([('Re10k-1','Room'),('Waymo-405841','Waymo'),('Dl3dv-2','Garden')]):
            y=365+j*135
            full=next(x for x in P2 if x['scene']==scene and x['mode']=='full');sparse=next(x for x in P2 if x['scene']==scene and x['mode']=='sparse')
            text(d,(80,y),title,38,INK,True);text(d,(460,y),f"{full['input_count']} / {sparse['input_count']}",40,TEAL,True)
            for offset,row,color in [(0,full,TEAL),(49,sparse,GOLD)]:
                value=float(row['psnr']);d.rounded_rectangle((990,y+offset,990+value/26*640,y+offset+33),radius=6,fill=color)
                text(d,(1650,y+offset-5),f'{value:.2f}',32,color,True)
        text(d,(990,290),'Held-out PSNR (dB)',30,MUTED,True)
        text(d,(1000,800),'Full input',28,TEAL,True);text(d,(1290,800),'Sparse input',28,GOLD,True)
        text(d,(80,800),'Sparse intervals: 1/30, 1/10, 1/30',28,MUTED)
    elif sid=='failure':
        for j,(row,name) in enumerate([(0,'Reference'),(1,'Full input'),(2,'Sparse input')]):
            x=72+j*600;label(d,(x,220),name,TEAL if row==1 else GOLD if row==2 else MUTED)
            picture(im,asset('Re10k-1',row,0,part=2),(x,268,568,430))
        panel(d,(72,737,1848,847));text(d,(100,751),'142 input images → 6 keyframes',40,TEAL,True)
        text(d,(1050,751),'7 input images → 4 keyframes',36,GOLD,True)
        text(d,(100,808),'Full run initialized at the sequence end. Early test viewpoints remain difficult.',28,INK)
    elif sid=='next':
        steps=[('SELECT','Poorly covered views'),('GENERATE / RESTORE','Additional observations'),('RECONSTRUCT','Update the scene')]
        for j,(title,sub) in enumerate(steps):
            x=72+j*600;panel(d,(x,235,x+568,435),outline=TEAL if j==phase else None)
            text(d,(x+28,265),title,36,TEAL,True);text(d,(x+28,347),sub,30,INK)
        text(d,(80,485),'Next experiment: at least TWO rounds',48,INK,True)
        text(d,(80,558),'Same untouched test set  ·  Check geometric consistency',32,MUTED)
        panel(d,(72,635,1848,852))
        text(d,(100,654),'Completed: 12 initialization runs + 6 full / sparse runs',36,TEAL,True)
        text(d,(100,716),'References: COLMAP · 3DGS (Kerbl et al., 2023) · VGGT (Wang et al., 2025)',24,MUTED)
        text(d,(100,752),'VGGT-Ω (Wang et al., 2026) · DA3 (Lin et al., 2025) · i3dgs (Meuleman et al., 2026)',24,MUTED)
        text(d,(100,801),'AI assistance: Codex for implementation and production; synthetic English narration.',22,MUTED)
    return im

def ass_time(seconds):
    c=round(seconds*100);h,c=divmod(c,360000);m,c=divmod(c,6000);s,c=divmod(c,100)
    return f'{h}:{m:02d}:{s:02d}.{c:02d}'

def srt_time(seconds):
    ms=round(seconds*1000);h,ms=divmod(ms,3600000);m,ms=divmod(ms,60000);s,ms=divmod(ms,1000)
    return f'{h:02d}:{m:02d}:{s:02d},{ms:03d}'

async def synthesize():
    import edge_tts
    WORK.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    for i,scene in enumerate(STORY['scenes']):
        path=WORK/f'voice-{i:02d}.mp3'; meta=WORK/f'voice-{i:02d}.json'
        if path.exists() and meta.exists():continue
        for attempt in range(3):
            try:
                bounds=[]
                comm=edge_tts.Communicate(scene['narration'],STORY['voice'],boundary='WordBoundary',receive_timeout=40)
                with path.open('wb') as f:
                    async for chunk in comm.stream():
                        if chunk['type']=='audio':f.write(chunk['data'])
                        elif chunk['type']=='WordBoundary':bounds.append(chunk)
                assert bounds and path.stat().st_size>1000
                meta.write_text(json.dumps(bounds,ensure_ascii=False),encoding='utf-8')
                print('VOICE',i,round(duration(path),2),scene['duration'],flush=True);break
            except Exception:
                if attempt==2:raise
                await asyncio.sleep(2)

def build():
    WORK.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    captions=[];offset=0;qc=[]
    for i,scene in enumerate(STORY['scenes']):
        seconds=scene['duration'];raw=duration(WORK/f'voice-{i:02d}.mp3')
        tempo=raw/(seconds-1.4)
        if not .78<=tempo<=1.22:raise ValueError(f'Scene {i} requires tempo {tempo:.3f}; edit narration')
        voice=WORK/f'voice-{i:02d}.wav'
        run(['ffmpeg','-hide_banner','-loglevel','error','-y','-i',str(WORK/f'voice-{i:02d}.mp3'),'-af',f'atempo={tempo:.8f},adelay=650|650,apad', '-t',str(seconds),'-ar','48000','-ac','2',str(voice)])
        files=[]
        for phase in range(3):
            p=WORK/f'scene-{i:02d}-{phase}.png';render_scene(i,phase).save(p);files.append(p)
        listing=WORK/f'frames-{i:02d}.txt'
        listing.write_text(''.join(f"file '{p.as_posix()}'\nduration {seconds/3:.8f}\n" for p in files)+f"file '{files[-1].as_posix()}'\n",encoding='utf-8')
        clip=WORK/f'clip-{i:02d}.mp4'
        if '--remux' not in sys.argv:
            run(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','concat','-safe','0','-i',str(listing),'-i',str(voice),'-t',str(seconds),'-vf',f'fps=30,fade=t=in:st=0:d=0.18,fade=t=out:st={seconds-.18}:d=0.18','-c:v','libx264','-preset','fast','-crf','19','-pix_fmt','yuv420p','-c:a','aac','-b:a','160k',str(clip)])
        bounds=json.loads((WORK/f'voice-{i:02d}.json').read_text());group=[]
        original_words=scene['narration'].split();position=0
        for boundary in bounds:
            count=len(boundary['text'].split())
            restored=' '.join(original_words[position:position+count])
            clean=lambda value:re.sub(r'[^a-z0-9]','',value.lower())
            assert clean(restored)==clean(boundary['text']), (restored,boundary['text'])
            boundary['text']=restored;position+=count
        assert position==len(original_words)
        for j,b in enumerate(bounds):
            group.append(b)
            phrase=' '.join(v['text'] for v in group)
            if len(phrase)>110 or (len(phrase)>32 and re.search(r'[.!?]$',b['text'])) or j==len(bounds)-1:
                start=offset+.65+group[0]['offset']/1e7/tempo
                stop=offset+.65+(b['offset']+b['duration'])/1e7/tempo+.12
                for spoken,written in [('V G G T','VGGT'),('D A three Base','DA3-BASE'),('eye three D G S','i3dgs'),('P S N R','PSNR'),('Colmap','COLMAP'),('Omega','Ω')]:
                    phrase=phrase.replace(spoken,written)
                captions.append((start,min(stop,offset+seconds-.2),phrase));group=[]
        qc.append({'scene':scene['id'],'duration':seconds,'source_voice_duration':raw,'tempo':tempo,'start':offset})
        print('CLIP',i,seconds,'tempo',round(tempo,3),flush=True);offset+=seconds
    assert offset==240
    merged=[]
    for a,b,t in captions:
        if b-a<1.25 and merged and a-merged[-1][1]<.5 and len(merged[-1][2])+len(t)<150:
            previous=merged.pop();merged.append((previous[0],b,previous[2]+' '+t))
        else:merged.append((a,b,t))
    captions=merged
    captions=[(a,min(b,captions[j+1][0]-.04) if j+1<len(captions) else b,t) for j,(a,b,t) in enumerate(captions)]
    assert all(a<b for a,b,t in captions)
    ass='''[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
WrapStyle: 0
[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Segoe UI,40,&H00FFFFFF,&H00FFFFFF,&H00100B06,&H00100B06,0,0,0,0,100,100,0,0,3,2,0,2,130,130,35,1
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
'''
    for a,b,t in captions:ass+=f'Dialogue: 0,{ass_time(a)},{ass_time(b)},Default,,0,0,0,,{t}\n'
    (WORK/'captions.ass').write_text(ass,encoding='utf-8')
    (OUT/'project4-English.srt').write_text('\n'.join(f'{i+1}\n{srt_time(a)} --> {srt_time(b)}\n{t}\n' for i,(a,b,t) in enumerate(captions)),encoding='utf-8')
    clips=WORK/'clips.txt';clips.write_text(''.join(f"file '{(WORK/f'clip-{i:02d}.mp4').as_posix()}'\n" for i in range(9)),encoding='utf-8')
    joined=WORK/'joined.mp4';run(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','concat','-safe','0','-i',str(clips),'-c','copy',str(joined)])
    target=OUT/'project4-XingjianLIXiangnanGAO.mp4'
    # Join PCM samples before the final AAC encode to avoid encoder padding at clip boundaries.
    with wave.open(str(WORK/'narration.wav'),'wb') as combined:
        for i,scene in enumerate(STORY['scenes']):
            with wave.open(str(WORK/f'voice-{i:02d}.wav'),'rb') as piece:
                if i==0:combined.setparams(piece.getparams())
                assert piece.getframerate()==48000 and piece.getnframes()==scene['duration']*48000
                combined.writeframes(piece.readframes(piece.getnframes()))
    # Relative subtitle path avoids drive-letter escaping in FFmpeg's filter parser.
    subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-i','joined.mp4','-i','narration.wav','-map','0:v:0','-map','1:a:0','-vf',"ass=captions.ass",'-af','loudnorm=I=-16:TP=-1.5:LRA=9','-t','240','-c:v','libx264','-preset','fast','-crf','19','-pix_fmt','yuv420p','-c:a','aac','-b:a','160k','-ar','48000','-movflags','+faststart',str(target)],cwd=WORK,check=True)
    (OUT/'production.json').write_text(json.dumps({'voice':STORY['voice'],'synthetic_narration':True,'width':W,'height':H,'fps':30,'target_seconds':240,'scenes':qc},indent=2),encoding='utf-8')
    (OUT/'narration-English.txt').write_text('\n\n'.join(f"{i+1}. {s['title']}\n{s['narration']}" for i,s in enumerate(STORY['scenes'])),encoding='utf-8')
    print('DONE',target,flush=True)

if __name__=='__main__':
    if '--frames' in sys.argv:
        WORK.mkdir(parents=True,exist_ok=True)
        for i in range(9):render_scene(i,1).save(WORK/f'preview-{i:02d}.png')
    elif '--voice' in sys.argv:asyncio.run(synthesize())
    elif '--build' in sys.argv:build()
    else:
        asyncio.run(synthesize());build()
