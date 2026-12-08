import wave
import pandas as pd
from piper import PiperVoice as pv
from piper import SynthesisConfig as sc
from sympy.solvers.diophantine.diophantine import length

mdoutt = "./rawtts/piper/"
mdpth = "./models/piper/hu/"
models_path = {"imre":"hu_HU-imre-medium.onnx","anna":"hu_HU-anna-medium.onnx","berta":"hu_HU-berta-medium.onnx"}
mabc = pd.read_csv("data/magyarabc.csv")
mabc = dict(zip(mabc["Betű"],mabc["Hívószó"]))
m123 = pd.read_csv("data/magyar123.csv")
m123 = dict(zip(m123["Szám"],m123["Hívószó"]))

for i in models_path.keys():
    beszelo = pv.load(mdpth+models_path[i])
    for j in mabc.keys():
        fn = mdoutt +i+"/" + j + ".wav"
        with wave.open(fn, "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(beszelo.config.sample_rate)
            beszelo.synthesize_wav(mabc[j]+".", f)
    setig = sc(length_scale=1.5,noise_scale=0.5,noise_w_scale=0.45)
    for j in m123.keys():
        fn = mdoutt +i+"/" + str(j) + ".wav"
        with wave.open(fn, "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(beszelo.config.sample_rate)
            beszelo.synthesize_wav(m123[j] + ".", f,setig)

