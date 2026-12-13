import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({'font.family':'serif','font.size':7})
fig,ax=plt.subplots(figsize=(7.0,2.35)); ax.set_xlim(0,100); ax.set_ylim(0,34); ax.axis('off')
GREY='#f2f2f2'; EDGE='#555555'; A='#f47230'; B='#00b894'; FIX='#257de0'
def box(x,y,w,h,t,fc='white',ec=EDGE,lw=0.8,ls='-',fs=7,bold=False):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.25,rounding_size=0.8',fc=fc,ec=ec,lw=lw,ls=ls))
    ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs,weight='bold' if bold else 'normal')
def arr(x1,y1,x2,y2,c='#333333',ls='-'):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=7,lw=0.8,color=c,ls=ls,shrinkA=1,shrinkB=1))
# input
box(0.5,13,8,8,'Frame\n640×640')
# detector
ax.add_patch(FancyBboxPatch((11,6.5),14,21,boxstyle='round,pad=0.3,rounding_size=1',fc=GREY,ec=EDGE,lw=0.7,ls='--'))
ax.text(18,28.6,'YOLOv10x (frozen)',ha='center',fontsize=7)
box(12.5,20,11,4.5,'Backbone'); box(12.5,13.5,11,4.5,'Neck'); box(12.5,7.5,11,4.5,'Head (boxes)')
arr(8.8,17,11.8,17)
# scene branch
box(29,22,13,6,'GRU\nscene context')
arr(23.8,22.2,28.6,25)
# object branch
box(29,6,13,11,'RoIAlign + CBAM\n+ box embedding\n(≤20 objects,\nconf ≥ 0.10)')
arr(23.8,21.5,28.6,14); arr(23.8,15.7,28.6,12); arr(23.8,9.7,28.6,9)
# track B
box(45,6,13,11,'Object\nself-attention\n(Track B)',fc='#e6f7f2',ec=B,lw=1.2,ls='--')
arr(42.3,11.5,44.6,11.5)
# scene-object attention
box(61,9,13,16,'Scene–object\nmulti-head\nattention\n(scores $s^n$)')
arr(58.3,11.5,60.6,13); arr(42.3,25,60.6,21)
# queue+classifier
box(77,13,10,8,'Frame queue\n+ 2-layer\nclassifier')
arr(74.3,17,76.6,17)
box(90,13,9,8,'Risk $r_t$\n(alarm if\n$r_t$ ≥ th)')
arr(87.3,17,89.6,17)
# losses
box(66,26.5,33,6.5,'AdaLEA loss (+ focal term: Track A)\n$\\Phi(e-1)$ = previous validation mTTA (our fix)',fc='#fdeee6',ec=A,lw=1.2,ls='--',fs=6.3)
arr(94.5,21.3,94.5,26.1,c=A)
box(60,0.3,39.5,5,'Ranking loss $L_R$ on scores $s^n$, IoU-matched to accident boxes\n(boxes rescaled to 640×640 + flipped: our fix)',fc='#e8f1fc',ec=FIX,lw=1.2,ls='--',fs=5.8)
arr(67.5,8.6,67.5,5.6,c=FIX)
fig.tight_layout(pad=0.1); fig.savefig('docs/fig_architecture_tracks.png',dpi=300)
