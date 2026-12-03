"""Optional real ASR integration; not executed in this checkpoint.
Requires transformers, torch, ffmpeg and a locally available Whisper snapshot.
Input WAV must be authorised for processing. No network access is requested.
"""
import argparse, hashlib, json, time
from pathlib import Path


def main():
    from transformers import pipeline
    p=argparse.ArgumentParser();p.add_argument('snapshot',type=Path);p.add_argument('wav',type=Path);p.add_argument('--device',type=int,default=-1);a=p.parse_args()
    if not a.snapshot.is_dir() or not a.wav.is_file():
        raise SystemExit('Provide a local checkpoint snapshot and authorised WAV')
    pipe=pipeline('automatic-speech-recognition',model=str(a.snapshot.resolve()),device=a.device)
    t=time.perf_counter();out=pipe(str(a.wav.resolve()));elapsed=time.perf_counter()-t
    print(json.dumps({'snapshot':a.snapshot.name,'audio_sha256':hashlib.sha256(a.wav.read_bytes()).hexdigest(),'wall_seconds':elapsed,'text':out['text']},ensure_ascii=False))

if __name__=='__main__':main()
