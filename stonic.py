from supertonic import TTS
import pandas as pd
mabc = pd.read_csv("data/magyarabc.csv")
mabc = dict(zip(mabc["Betű"],mabc["Hívószó"]))
m123 = pd.read_csv("data/magyar123.csv")
m123 = dict(zip(m123["Szám"],m123["Hívószó"]))

tts = TTS(auto_download=True)
emb = ("M1","M2","M3","F1","F2","F3")

for i in emb:
    mdoutt = "./rawtts/super/"+i+"/"
    style = tts.get_voice_style(voice_name=i)
    for j in mabc.keys():
        fn = mdoutt + j + ".wav"
        wav, duration = tts.synthesize(mabc[j]+'.', voice_style=style, lang="hu")
        tts.save_audio(wav, fn)

    for j in m123.keys():
        fn = mdoutt +  f"/{j}" + ".wav"
        wav, duration = tts.synthesize(m123[j], voice_style=style, lang="hu")
        tts.save_audio(wav, fn)