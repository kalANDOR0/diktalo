Diktalo

Fonetikus abc hangfelismerő.
A projekt TTS-ek segítségével előállított dataset-et használ, annak érdekében ne legyen benne hibás adat és könnyen hatalmas mennyiségben álljon elő.
„data” mappában található címkézett generáláshoz a szótár.
„noises” mappában vannak elkülönítve Train-Test zajok.
Generáláshoz Edge tts (edg.py), Google tts (gugli.py) és Supertonic 3 (stonic.py) használtam.
nase.py vágja alá a zajokat a tiszta hangmintákra, torzítja el a beszédhangot és manifest.csv-be elmenti a szükséges címkéket. 
train.py tanít fel egy üres cnn-t vagy egy resnet18 modelt, ennek kiválasztása és tanítás paraméterei kód elején található CONFIG-ban változtatható.
