# NeuroInspiredcomputing

Dieses Projekt nimmt Trainingsbilder mit einer Kamera auf, trainiert ein CNN,
exportiert das Modell nach ONNX und verwendet es anschließend für eine
Live-Klassifikation.

Eine ausführlichere Erklärung des Codes steht in `docs/TECHNIK.md`.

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

RGB-Bilder werden als JPEG gespeichert. Motion-Masken werden als verlustfreie
PNG-Dateien gespeichert. Weiß bedeutet Bewegung, Schwarz bedeutet keine
Bewegung.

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

Der erste Ordner unter `data` ist der Name des späteren Modells. Jeder Ordner
darunter ist eine Klasse. Jede Klasse braucht mindestens zwei Bilder.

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

Der Trainingsbefehl trainiert jeden direkten Unterordner von `data`. Bei
`data/rgb` entsteht deshalb `models/rgb.pt`. Die Anzahl der Ausgänge wird aus
den Klassenordnern bestimmt. Zwei Klassen erzeugen bei AlexNet automatisch
einen letzten Layer mit zwei Ausgängen.

AlexNet wird in diesem Projekt aktuell neu initialisiert. Es werden keine
vortrainierten ImageNet-Gewichte geladen.

## ONNX exportieren

```powershell
python main.py export
```

Für `models/rgb.pt` entstehen:

```text
models/rgb.onnx
models/rgb.labels.txt
```

Die Labeldatei enthält die Reihenfolge der Ausgänge. Die ONNX-Ausgabe enthält
Logits. Der größte Logit bestimmt die vorhergesagte Klasse.

## Live-Kamera starten

```powershell
python main.py camera
```

Oder kurz:

```powershell
python main.py
```

Mit `q` wird die Kamera beendet. Alle `models/*.onnx` werden automatisch
geladen. Für jedes ONNX-Modell muss eine gleichnamige `.labels.txt` vorhanden
sein.

## Bildgröße

Die aktuelle Standardgröße steht in `config.py`:

```python
image_size: int = 128
```

Darum erwartet das aktuelle `rgb.onnx` eine Eingabe mit der Form
`[1, 3, 128, 128]`.

Für die bei ImageNet übliche Größe kann der Wert auf 224 geändert werden. Für
echte zusätzliche Details sollten anschließend auch neue Bilder aufgenommen
werden:

```powershell
python training_image_recorder.py --image-size 224
python main.py train alexnet
python main.py export
```

Bereits als 128 mal 128 Pixel gespeicherte Bilder erhalten durch Hochskalieren
keine neuen Details.

## Wichtige Dateien

- `main.py`: Auswahl zwischen Kamera, Training und Export.
- `training_image_recorder.py`: Aufnahme der Trainingsbilder.
- `camera.py`: Optical Flow, Motion-Maske, Tracking und Live-Anzeige.
- `data.py`: Laden und Aufteilen des Datasets.
- `model.py`: ProkrastCNN, AlexNet und GoogLeNet.
- `train.py`: Training und Speichern der Checkpoints.
- `export.py`: Export der Checkpoints nach ONNX.
- `classifier.py`: Ausführen der ONNX-Modelle.
- `config.py`: Bildgröße, Batchgröße, Epochen und Pfade.
- `docs/TECHNIK.md`: Technische Erklärung des Codes.

## Tests

```powershell
python -m unittest discover -s tests -v
```

Die Tests benötigen keine Kamera und schreiben keine Modelle in den normalen
`models`-Ordner.

## Aktuelle Einschränkungen

- AlexNet verwendet noch kein ImageNet-Transfer-Learning.
- Training mit einer anderen Architektur überschreibt den Checkpoint mit
  demselben Datasetnamen, zum Beispiel `models/rgb.pt`.
- Die Live-Klassifikation übergibt aktuell RGB-Bilder an alle ONNX-Modelle. Ein
  späteres `foreground.onnx` braucht deshalb noch eine Zuordnung, damit es die
  Motion-Maske statt des RGB-Bildes erhält.
