"""where things are, from the environment, so that no script knows anybody's disk:
VOICE_ENGINE  folder with shadow.exe (sings along a recording's pitch), sing.exe and Source/ (Evensong: EV_NUMBER (name, value) can be set through a file in EV_TUNE)
VOICE_PAIRS   folder with pairs.py (Evensong's: items(), script(), held()): phrases by real singers and what the engine needs to sing the same
VOICE_WORDS   folder with a wav2vec2 phoneme recogniser (lv-60-espeak) and words.py, which sorts its signs into sounds
VOICE_VOCALSET folder with VocalSet's wav files
VOICE_OUT     where singing and judging leave their files"""
import os,sys
def need(k):
    v=os.environ.get(k)
    if not v: sys.exit(f'{k} is not set. '+__doc__)
    return v.replace('\\','/').rstrip('/')
FAULTS=os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..')).replace('\\','/'); ENGINE,PAIRS,OUT=need('VOICE_ENGINE'),need('VOICE_PAIRS'),need('VOICE_OUT'); os.makedirs(OUT,exist_ok=True); sys.path[:0]=[FAULTS,os.path.dirname(os.path.dirname(FAULTS))]; sys.dont_write_bytecode=True
