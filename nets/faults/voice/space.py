"""which of the voice's numbers may be turned, and how far. Ranges go far beyond the safe ones: inside those, everything together changed .01 to .9 % of the loudness, which nobody hears"""
import re,glob,os,json; from where import ENGINE,FAULTS
TODAY={}
for f in glob.glob(ENGINE+'/Source/*.h')+glob.glob(ENGINE+'/Source/*.cpp'):
    for n,v in re.findall(r'EV_(?:NUMBER|MEMBER) *\( *(\w+) *, *(-?[\d.]+)f? *\)',open(f,encoding='utf8').read()): TODAY[n]=float(v)
VOICE=dict(kRingMore=(0,1),kShutMore=(-1.2,1.5),kRdMore=(-.7,.6),kNoiseTimes=(.3,4),kAirIn=(.04,.3),kWide1=(.5,2),kWide2=(.4,2),kWideOpen=(.2,1.6),kWide3=(-.3,1),kWide4=(-60,150),kWide5=(-90,120),kOpenJaw=(-2.5,3),kJawBack=(-2.5,3),kTongue=(-2,2),kOpen3=(1,5),kOpen4=(1,6),kOpen5=(1,6))
MOVE=dict(kSwell=(0,8),kSwellIn=(.12,1.2),kDies=(0,7),kDiesAfter=(.3,3),kRunsOut=(0,7),kSwellFrom=(.1,2.5),kHigher=(0,1.2),kSigh=(.3,1.5),kCarry=(0,1),kGlideEarly=(0,.1),kGap=(1,12),kOpens=(.03,.6),kComes=(1,6),kGoes=(.08,.6),kOwnSwell=(0,3),kJaw=(.2,1.3),kInto=(2,16),kTurn=(.015,.16),kRest=(0,.7),kRestJaw=(0,.7),kPast=(0,.9),kLight=(-6,0),kSchwa=(-5,0),kClosed=(-4,1),kLuck=(0,2.5))
WIDE={**VOICE,**MOVE}; assert all(k in TODAY for k in WIDE),[k for k in WIDE if k not in TODAY]
BASE=dict(kRows=1.); LEAVE='kOpen3 kOpen4 kOpen5 kComes kDies kDiesAfter kSigh kCarry kRingMore kGlideEarly'.split()      # no effect at any value; a question of taste; costs the words their clarity
FREE={k:v for k,v in WIDE.items() if k not in LEAVE}; FREE.update(kNoiseTimes=(.4,1.6),kAirIn=(.06,.12),kWide1=(.5,2),kWide2=(.4,2))      # breath: two of the judges cannot get enough of it. widths: below this the vibrato pumps
B0=dict({k:TODAY[k] for k in WIDE},**BASE)
