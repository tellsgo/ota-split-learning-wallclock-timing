"""Find standalone TikZ figures in a compiled manuscript at 100 dpi."""
import argparse, subprocess
from pathlib import Path
import numpy as np
from PIL import Image, ImageChops
from scipy.signal import fftconvolve
p=argparse.ArgumentParser(); p.add_argument('submission_pdf',type=Path); p.add_argument('--output',type=Path,default=Path('tikz_rasters')); a=p.parse_args(); a.output.mkdir(parents=True,exist_ok=True)
here=Path(__file__).resolve().parent
for fig,page in [(2,8),(4,11)]:
 for label,pdf,page_no in [('repo',here/f'fig{fig}.pdf',1),('page',a.submission_pdf,page)]:
  subprocess.run(['pdftoppm','-f',str(page_no),'-l',str(page_no),'-singlefile','-r','100','-png',str(pdf),str(a.output/f'fig{fig}_{label}')],check=True)
 x=Image.open(a.output/f'fig{fig}_repo.png').convert('RGB'); full=Image.open(a.output/f'fig{fig}_page.png').convert('RGB')
 # Match ink against ink; squared error with page-region energy penalizes extra ink.
 t=255-np.asarray(x.convert('L'),dtype=float); im=255-np.asarray(full.convert('L'),dtype=float)
 cross=fftconvolve(im,t[::-1,::-1],mode='valid'); energy=fftconvolve(im*im,np.ones(t.shape),mode='valid'); loss=energy-2*cross
 y0,x0=np.unravel_index(loss.argmin(),loss.shape); crop=full.crop((x0,y0,x0+x.width,y0+x.height)); crop.save(a.output/f'fig{fig}_submitted.png')
 diff=ImageChops.difference(x,crop); print(f'Figure {fig}: page {page}, crop ({x0},{y0}), {x.size}, max channel difference {max(v[1] for v in diff.getextrema())}')
