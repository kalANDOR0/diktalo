#hu-HU-NoemiNeural                  Female    General                Friendly, Positive
#hu-HU-TamasNeural                  Male      General                Friendly, Positive
import edge_tts as et
import pandas as pd
mdoutt = "./rawtts/edgehu/"
models_path = {"Noemi" :"hu-HU-NoemiNeural","Tamas":  "hu-HU-TamasNeural" }
mabc = pd.read_csv("data/magyarabc.csv")
mabc = dict(zip(mabc["Betű"],mabc["Hívószó"]))
m123 = pd.read_csv("data/magyar123.csv")
m123 = dict(zip(m123["Szám"],m123["Hívószó"]))


for i in models_path.keys():
    for j in mabc.keys():
        fn = mdoutt + i + "/" + j + ".wav"
        beszelo = et.Communicate(mabc[j],models_path[i])
        beszelo.save_sync(fn)
    for j in m123.keys():
        fn = mdoutt + i + "/" + f"{j}" + ".wav"
        beszelo = et.Communicate(m123[j],models_path[i])
        beszelo.save_sync(fn)