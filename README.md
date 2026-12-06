# NeuroInspiredcomputing

Dieses Projekt nimmt Trainingsbilder mit einer Kamera auf, trainiert ein CNN,
exportiert das Modell nach ONNX und verwendet es anschließend für eine
Live-Klassifikation.

## Installation

Empfohlen ist Python 3.12.

Windows PowerShell:

```powershell
py -3.12 -m venv .venv-312
.venv-312\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Linux oder macOS:

```sh
python3.12 -m venv .venv-312
source .venv-312/bin/activate
python -m pip install -r requirements.txt
```

## Trainingsbilder aufnehmen

```powershell
python training_image_recorder.py
```

In der Oberfläche:

1. Ein Label eingeben, zum Beispiel `Philipp@home`.
2. `RGB` oder `Motion-Maske (S/W)` auswählen.
3. Mit `Erstellen` die Aufnahme starten.
4. Mit `Stoppen` den Abschnitt beenden.

Die Ordnerstruktur sieht so aus:

```text
data/
  rgb/
    Philipp@home/
      bild1.jpg
    null@home/
      bild1.jpg
  foreground/
    Philipp@home/
      maske1.png
    null@home/
      maske1.png
```

Optionale Einstellungen der Aufnahme:

```powershell
python training_image_recorder.py --camera 0 --image-size 128
```

## Modell trainieren

Einfaches Projekt-CNN:

```powershell
python main.py train prokrastcnn
```

AlexNet:

```powershell
python main.py train alexnet
```

GoogLeNet:

```powershell
python main.py train googlenet
```

Ohne Architekturangabe wird `prokrastcnn` verwendet.

## ONNX exportieren

```powershell
python main.py export
```

Für `models/rgb.pt` entstehen:

```text
models/rgb.onnx
models/rgb.labels.txt
```

## Live-Kamera starten


```powershell
python main.py
```

 q quit

## Bildgröße

Die aktuelle Standardgröße steht in `config.py`:

```python
image_size: int = 128
```

Darum erwartet das aktuelle `rgb.onnx` eine Eingabe mit der Form
`[1, 3, 128, 128]`.

```powershell
python training_image_recorder.py --image-size 224
python main.py train alexnet
python main.py export
```

## Tests

```powershell
python -m unittest discover -s tests -v
```

Die Tests benötigen keine Kamera und schreiben keine Modelle in den normalen
`models`-Ordner.

