"""Independent CPU transcription of generated narration for content review."""
from pathlib import Path
import sys,json,subprocess
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tmp/asr-deps'))
import numpy as np
from faster_whisper import WhisperModel

def main():
    model=WhisperModel('tiny.en',device='cpu',compute_type='int8',cpu_threads=4,download_root=str(ROOT/'tmp/asr-models'),local_files_only=True)
    for path in sorted((ROOT/'tmp/video-hkustgz').glob('qwen-??.wav')):
        target=path.with_suffix('.asr.json')
        if target.exists() and target.stat().st_mtime>path.stat().st_mtime:continue
        pcm=subprocess.check_output(['ffmpeg','-v','error','-i',str(path),'-f','f32le','-ac','1','-ar','16000','-'])
        segments,_=model.transcribe(np.frombuffer(pcm,dtype=np.float32),language='en',beam_size=3,condition_on_previous_text=False,word_timestamps=True)
        data=[{'start':s.start,'end':s.end,'text':s.text,'words':[{'start':w.start,'end':w.end,'word':w.word} for w in (s.words or [])]} for s in segments]
        target.write_text(json.dumps(data,indent=2),encoding='utf-8')
        print(path.name, ' '.join(s['text'] for s in data),flush=True)

if __name__=='__main__':main()
