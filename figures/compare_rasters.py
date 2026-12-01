"""Compare generated figure PDFs with a directory of submitted figure PDFs at 100 dpi."""
import argparse, subprocess, tempfile
from pathlib import Path
from PIL import Image, ImageChops, ImageStat
p=argparse.ArgumentParser(); p.add_argument('submitted',type=Path); p.add_argument('--output',type=Path,default=Path('figure_rasters')); a=p.parse_args()
here=Path(__file__).resolve().parent
a.output.mkdir(parents=True,exist_ok=True)
for no,generated,submitted in [(1,'fig1_scene.pdf','fig_scene.pdf'),(3,'fig4_cdl_rho.pdf','fig4_cdl_rho.pdf'),(5,'fig_results.pdf','fig_results.pdf'),(6,'fig_codebook.pdf','fig_codebook.pdf')]:
    for label,src in [('repo',here/generated),('submitted',a.submitted/submitted)]:
        subprocess.run(['pdftoppm','-f','1','-l','1','-singlefile','-r','100','-png',str(src),str(a.output/f'fig{no}_{label}')],check=True)
    x=Image.open(a.output/f'fig{no}_repo.png').convert('RGB'); y=Image.open(a.output/f'fig{no}_submitted.png').convert('RGB')
    if x.size!=y.size: print(f'Figure {no}: dimensions differ {x.size} {y.size}'); continue
    diff=ImageChops.difference(x,y); print(f'Figure {no}: {x.size}, max channel difference {max(v[1] for v in diff.getextrema())}')
