"""Generate the user-authorized two-speaker course narration locally."""
from pathlib import Path
import sys,json,time
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'tmp/qwen-app'),str(ROOT/'tmp/qwen-deps')]
import torch
import soundfile as sf
from qwen_tts import Qwen3TTSModel

def main():
    work=ROOT/'tmp/video-duo';work.mkdir(exist_ok=True,parents=True)
    story=json.loads((ROOT/'output/video-hkustgz/storyboard.json').read_text(encoding='utf-8'))
    story['voice']='Qwen3-TTS-12Hz-0.6B-Base / authorized Xingjian LI and Xiangnan GAO references'
    story['timing']='Natural speech with short scene pauses; no fixed 240-second constraint'
    story['content_version']='Existing HKUSTGZ progress video; later experiments are not incorporated'
    for i,s in enumerate(story['scenes']):s['speaker']='Xingjian LI' if i<5 else 'Xiangnan GAO'
    story['scenes'][4]['narration']+=' Now I will hand over to my teammate, who will discuss resource costs and sparse reconstruction.'
    story['scenes'][5]['narration']='Thank you. Let us now look at the resources needed to run these methods. '+story['scenes'][5]['narration']
    (work/'storyboard.json').write_text(json.dumps(story,ensure_ascii=False,indent=2),encoding='utf-8')
    model=Qwen3TTSModel.from_pretrained(str(ROOT/'tmp/tts-models/Qwen3-TTS-0.6B-Base'),device_map='cuda:0',dtype=torch.bfloat16,attn_implementation='sdpa')
    ref_text='Our project explores how photographs can be turned into a three-dimensional scene.'
    references={'Xingjian LI':ROOT/'tmp/voice-clone/reference.wav','Xiangnan GAO':ROOT/'tmp/voice-duo/gxn-reference.wav'}
    prompts={speaker:model.create_voice_clone_prompt(ref_audio=str(path),ref_text=ref_text,x_vector_only_mode=False) for speaker,path in references.items()}
    log_path=work/'generation.json'
    records=json.loads(log_path.read_text()) if log_path.exists() else []
    selected=int(sys.argv[sys.argv.index('--scene')+1]) if '--scene' in sys.argv else None
    for i,s in enumerate(story['scenes']):
        if selected is not None and i!=selected:continue
        path=work/f'qwen-{i:02d}.wav'
        if path.exists():continue
        torch.manual_seed(42+i);torch.cuda.reset_peak_memory_stats();start=time.time()
        print(f'GENERATING {i} {s["speaker"]}',flush=True)
        wavs,sr=model.generate_voice_clone(text=s['narration'],language='English',voice_clone_prompt=prompts[s['speaker']],max_new_tokens=1800)
        sf.write(path,wavs[0],sr)
        rec={'scene':i,'speaker':s['speaker'],'duration_seconds':len(wavs[0])/sr,'generation_seconds':time.time()-start,'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30}
        records.append(rec);log_path.write_text(json.dumps(records,indent=2),encoding='utf-8');print(json.dumps(rec),flush=True)

if __name__=='__main__':main()
