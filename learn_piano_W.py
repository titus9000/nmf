import sys
sys.path.append('C:\\Users\\augus\\python\\nmf')
import numpy as np
import librosa
from nmf import kl_div, is_nmf_mu
import math
import numpy as np
import matplotlib.pyplot as plt
import IPython.display as ipd
import soundfile as sf


fnames=['C:/Users/augus/Downloads/piano_{}.wav'.format(k) for k in ['C1','E1','G1','B2']]

n_fft=2048
K=len(fnames)
W = np.zeros([n_fft//2+1,K])

for k,fname in enumerate(fnames):
    y, sr = librosa.load(fname)#,duration=2)

    X = librosa.stft(y,n_fft=n_fft)
    freqs=librosa.fft_frequencies(sr=sr,n_fft=n_fft)
    V2=np.abs(X)**2
    v2=V2.sum()
    V=V2/v2
    W[:,[k]],_,_ = is_nmf_mu(V,K=1,niter=200,eps=1e-4)
    
np.savez('piano_nmf_W.npz', W=W)