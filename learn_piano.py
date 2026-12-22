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

fname='C:/Users/augus/Music/piano_nmf.wav'
y, sr = librosa.load(fname)#,duration=2)

n_fft=2048

X = librosa.stft(y,n_fft=n_fft)
freqs=librosa.fft_frequencies(sr=sr,n_fft=n_fft)
V2=np.abs(X)**2
v2=V2.sum()
V=V2/v2

npzfile=np.load('piano_nmf_W.npz')

W = npzfile['W']
K = W.shape[1]

W,H,cost = is_nmf_mu(V,W=W,niter=200,eps=1e-4)

# Wiener filtering
Vhat =W.dot(H)

for k in range(K):
    S=(W[:,[k]].dot(H[[k],:]))/Vhat*X
    s=librosa.istft(S,n_fft=n_fft)
    sf.write('C:/Users/augus/Music/piano_nmf_K4_s{}.wav'.format(k), s,sr)
    
#plt.plot(cost)
#plt.show()
np.savez('piano_nmf_K4.npz', W=W, H=H,X=X,y=y,sr=sr,n_fft=n_fft,K=K)