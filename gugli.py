from gtts import gTTS
import pandas as pd
mdoutt = "./rawtts/gtt/"

mabc = pd.read_csv("data/magyarabc.csv")
mabc = dict(zip(mabc["Betű"],mabc["Hívószó"]))
m123 = pd.read_csv("data/magyar123.csv")
m123 = dict(zip(m123["Szám"],m123["Hívószó"]))


for j in mabc.keys():
    fn = mdoutt  + j + ".wav"

    gTTS(mabc[j], lang='hu').save(fn)
for j in m123.keys():
    fn = mdoutt +  f"{j}" + ".wav"
    gTTS(m123[j], lang='hu').save(fn)


