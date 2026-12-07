import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.visualization import ImageNormalize, ZScaleInterval
from astropy.wcs import WCS

with fits.open("dsh_fit/stacked_B.fits") as h:
    data=np.asarray(h[0].data,dtype=np.float32)
wh=fits.getheader("wcs_B_fit_refit.fits").copy()
if int(wh.get("NAXIS",0))==0:
    wh["NAXIS"]=2; wh["NAXIS1"]=4788; wh["NAXIS2"]=3192
w=WCS(wh,naxis=2)
df=pd.read_csv("dsh_fit/standards_B.csv")
xs=df.x.to_numpy(); ys=df.y.to_numpy()
pad=160; x0,x1=max(0,xs.min()-pad),min(4788,xs.max()+pad); y0,y1=max(0,ys.min()-pad),min(3192,ys.max()+pad)
print("x0,x1,y0,y1 =",x0,x1,y0,y1, " -> w/h",(x1-x0)/(y1-y0))
norm=ImageNormalize(vmin=np.nanpercentile(data,5), vmax=np.nanpercentile(data,99.5))
fig=plt.figure(figsize=(17,6.6))
gs=fig.add_gridspec(1,3,width_ratios=[1.0,1.15,1.0],wspace=0.28)
ax1=fig.add_subplot(gs[0,0],projection=w); ax1.imshow(np.nan_to_num(data,nan=0),origin="lower",cmap="gray",norm=norm)
ax2=fig.add_subplot(gs[0,1],projection=w); ax2.imshow(np.nan_to_num(data,nan=0),origin="lower",cmap="gray",norm=norm)
ax2.set_xlim(x0,x1); ax2.set_ylim(y0,y1)
fig.canvas.draw()
for n,ax in (("ax1",ax1),("ax2",ax2)):
    print(n,"xlabel",repr(ax.get_xlabel()),"ylabel",repr(ax.get_ylabel()),
          "| xlim",np.round(ax.get_xlim(),1),"ylim",np.round(ax.get_ylim(),1),
          "| pos",round(ax.get_position().width,2),round(ax.get_position().height,2))
plt.close(fig)
