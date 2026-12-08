sajt = """import wave
from  piper import PiperVoice as pv

models_path = {"imre":"./models/hu_HU-imre-medium.onnx","anna":"./models/hu_HU-anna-medium.onnx","berta":"./models/hu_HU-berta-medium.onnx"}
output_wav_path = "./data/"
print("Loading model...")
for i, model_path in enumerate(models_path):
    voice = pv.load(model_path)
    #text = "heló te büdös cigány piton!"
    for j in mgh:
        fn = output_wav_path + str(i) + j+ ".wav"
        with wave.open(fn, "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(voice.config.sample_rate)
            voice.synthesize_wav(j,f)
    for j in mgh:
        for k in msh:
            text = j+k
            fn = output_wav_path + str(i)  + text + ".wav"
            with wave.open(fn, "wb") as f:
                f.setnchannels(1)
                f.setsampwidth(2)
                f.
                f.setframerate(voice.config.sample_rate)
                voice.synthesize_wav(text, f)
            text = k+j
            fn = output_wav_path + str(i)  + text + ".wav"
            with wave.open(fn, "wb") as f:
                f.setnchannels(1)
                f.setsampwidth(2)
                f.setframerate(voice.config.sample_rate)
                voice.synthesize_wav(text, f)
print("össze jött néger")
"""