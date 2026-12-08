"""Generate stock Qwen voices in an isolated local CUDA environment."""
from pathlib import Path
import sys, json, time
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'tmp/qwen-app'),str(ROOT/'tmp/qwen-deps')]
import torch
import soundfile as sf
from qwen_tts import Qwen3TTSModel

def main():
    out=ROOT/'tmp/video-hkustgz'
    out.mkdir(exist_ok=True,parents=True)
    print('CUDA',torch.__version__,torch.cuda.is_available(),flush=True)
    model=Qwen3TTSModel.from_pretrained(str(ROOT/'tmp/tts-models/Qwen3-TTS-0.6B-CustomVoice'),device_map='cuda:0',dtype=torch.bfloat16,attn_implementation='sdpa')
    story=json.loads((ROOT/'docs/video_storyboard.json').read_text(encoding='utf-8'))
    story['voice']='Qwen3-TTS-12Hz-0.6B-CustomVoice / Aiden'
    for scene in story['scenes']:
        scene['narration']=scene['narration'].replace('Each round will use the same untouched test set and geometric consistency checks.', 'We will evaluate each round on the same held-out test set and check geometric consistency.')
    story['scenes'][0]['narration']=story['scenes'][0]['narration'].replace('We are Xingjian Li and Xiangnan Gao. ','')
    (out/'storyboard.json').write_text(json.dumps(story,ensure_ascii=False,indent=2),encoding='utf-8')
    entries=enumerate(story['scenes']) if '--all' in sys.argv else [(0,story['scenes'][0])]
    log=[]
    for i,scene in entries:
        path=out/f'qwen-{i:02d}.wav'
        if path.exists():continue
        if '--only-last' in sys.argv and i != len(story['scenes'])-1:continue
        torch.manual_seed(42+i)
        torch.cuda.reset_peak_memory_stats()
        start=time.time()
        wavs,sr=model.generate_custom_voice(text=scene['narration'],language='English',speaker='Aiden',max_new_tokens=1600)
        sf.write(path,wavs[0],sr)
        record={'scene':i,'seconds':len(wavs[0])/sr,'generation_seconds':time.time()-start,'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30}
        log.append(record)
        print(json.dumps(record),flush=True)
        (out/'qwen-generation.json').write_text(json.dumps(log,indent=2))

if __name__=='__main__':main()
