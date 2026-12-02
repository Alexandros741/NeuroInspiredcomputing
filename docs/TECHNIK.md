# Technische Erklärung

Dieses Dokument erklärt den Codefluss des Projekts. Es beschreibt den aktuellen
Stand des Codes und keine geplanten Funktionen.

## Gesamtablauf

Der normale Ablauf besteht aus fünf Schritten:

1. `training_image_recorder.py` nimmt Bilder auf.
2. Die Bilder werden unter `data/<dataset>/<klasse>` gespeichert.
3. `train.py` lädt die Bilder und trainiert ein Modell.
4. `export.py` wandelt den PyTorch-Checkpoint in ONNX um.
5. `camera.py` und `classifier.py` verwenden das ONNX-Modell live.

## main.py

`main.py` ist der einfache Einstiegspunkt.

```text
python main.py camera
python main.py train alexnet
python main.py export
```

Beim Training wird das zweite Argument als Architektur an `train_all`
weitergegeben. Gültige Namen sind:

```text
prokrastcnn
alexnet
googlenet
```

Ohne Befehl startet `main.py` die Kamera.

## config.py

`TrainingConfig` enthält die zentralen Trainingswerte:

```text
image_size = 128
batch_size = 32
epochs = 30
learning_rate = 0.001
validation_fraction = 0.2
random_seed = 42
early_stopping_patience = 5
```

`DATASETS_DIR` zeigt auf `data`. `MODELS_DIR` zeigt auf `models`.

Die Bildgröße wird an drei Stellen wichtig:

- Der Recorder verwendet sie als Standardgröße.
- Der DataLoader skaliert jedes Bild auf diese Größe.
- Der Wert wird im Checkpoint und im ONNX-Modell gespeichert.

Wenn `image_size` geändert wird, muss das Modell neu trainiert und exportiert
werden.

## training_image_recorder.py

`TrainingImageRecorder` öffnet Kamera 0 über OpenCV und aktualisiert die
Vorschau über Tkinter.

Beim Start einer Aufnahme wird ein Zielordner erzeugt:

```text
data/<modus>/<label>/
```

Der Modus `rgb` speichert das normale Kamerabild als JPEG.

Der Modus `foreground` speichert eine Schwarz-Weiß-Motion-Maske als PNG. Die
Maske wird zuerst in der vollständigen Kameraauflösung berechnet. Erst danach
wird sie mit Nearest-Neighbor auf die Trainingsgröße skaliert. Dadurch bleiben
die Pixelwerte 0 und 255 erhalten.

Die Funktion `normalize_label` verhindert ungültige Windows-Dateinamen und
Pfadtrennzeichen im Label.

Die Funktion `prepare_training_image` erzeugt das Bild, das in der Vorschau
angezeigt und anschließend gespeichert wird.

## Motion-Maske in camera.py

`calculate_motion` verwendet Farnebäck Optical Flow. Für jeden Pixel entsteht
ein Bewegungsvektor mit horizontaler und vertikaler Richtung.

Aus dem Vektor wird die Bewegungsstärke berechnet. Ein Pixel wird weiß, wenn
seine Stärke größer als `MIN_MOTION_PIXELS` ist. Der aktuelle Wert ist 2.0.

Danach wird die Maske zweimal bereinigt:

```text
MORPH_OPEN  entfernt kleine einzelne Punkte
MORPH_CLOSE schließt kleine Lücken
```

`TrackedForegroundExtractor.extract` liefert vier Werte zurück:

```text
foreground: Ausschnitt des ersten erkannten Tracks oder das ganze Bild
mask: vollständige binäre Motion-Maske
flow_image: farbige Darstellung des Optical Flows
tracks: aktuell bekannte Tracking-Objekte
```

Der Trainingsrecorder verwendet aus dieser Rückgabe nur `mask`.

## Clustering und Tracking in camera.py

`cluster_flow_pixels` gruppiert bewegte Pixel nach ähnlichen
Bewegungsvektoren. Die Vektoren werden dafür mit
`FLOW_CLUSTER_THRESHOLD` quantisiert.

Cluster mit weniger als `MIN_CLUSTER_PIXELS` Pixeln werden verworfen. Für jeden
übrigen Cluster werden eine Bounding Box, die mittlere Bewegung und die
Pixelanzahl gespeichert.

`PersistentBoxTracker` vergleicht neue Boxen mit bereits bekannten Boxen.
Nahe Boxen behalten dieselbe ID. Ein Track bleibt auch ohne neue Bewegung
vorhanden und wird dann als `static` angezeigt.

In der Live-Kamera gilt:

- Grün bedeutet aktuell bewegt.
- Gelb bedeutet aktuell statisch.
- `Motion Mask` zeigt die Schwarz-Weiß-Maske.
- `Optical Flow` zeigt Richtung und Stärke der Bewegung farbig.

## data.py

`HierarchicalImageDataset` sucht rekursiv nach diesen Bildtypen:

```text
.jpg .jpeg .png .bmp .webp
```

Der Pfad relativ zum Dataset wird als Klasse verwendet. Beispiel:

```text
data/objects/kitchen/cup/bild.jpg
```

Für das Dataset `objects` lautet die Klasse `kitchen/cup`.

Die Klassennamen werden alphabetisch sortiert. Diese Reihenfolge bestimmt auch
die Nummern der Ausgänge und wird später in `.labels.txt` gespeichert.

Für jede Klasse werden ungefähr 20 Prozent der Bilder als Validierungsdaten
verwendet. Mindestens ein Bild bleibt im Training und mindestens ein Bild liegt
in der Validierung. Deshalb braucht jede Klasse mindestens zwei Bilder.

Die Transformation besteht aktuell aus:

```text
Resize auf image_size mal image_size
Umwandlung in einen Tensor
Wertebereich von 0 bis 1
```

Es findet beim normalen Projekttraining keine ImageNet-Normalisierung statt.

## model.py

`create_model` erzeugt eine Architektur mit der gewünschten Anzahl von Klassen.

```python
network = create_model("alexnet", 2)
```

Das Beispiel erzeugt AlexNet mit zwei Ausgängen. Der letzte Layer ist dann:

```text
Linear(4096, 2)
```

Die 1000 Ausgänge eines normalen ImageNet-Modells sind hier nicht fest
eingebaut.

Verfügbare Architekturen:

- `ProkrastCNN`: kleines CNN mit drei Convolution-Schichten.
- `AlexNet`: AlexNet-Aufbau mit anpassbarem letzten Layer.
- `GoogLeNet`: GoogLeNet-Aufbau mit Inception-Blöcken.

Alle drei Modelle werden aktuell neu initialisiert. Es werden keine
vortrainierten Torchvision-Gewichte geladen.

## train.py

`train_all` sucht alle direkten Unterordner von `data`.

```text
data/rgb         ergibt models/rgb.pt
data/foreground  ergibt models/foreground.pt
```

Für jedes Dataset ruft `train_all` die Funktion `train` auf.

`train` führt diese Schritte aus:

1. Dataset laden und pro Klasse aufteilen.
2. Modell mit der Anzahl der gefundenen Klassen erzeugen.
3. CUDA, MPS oder CPU auswählen.
4. `CrossEntropyLoss` als Verlustfunktion verwenden.
5. Mit `AdamW` trainieren.
6. Lernrate mit `ReduceLROnPlateau` reduzieren.
7. Nach jeder Epoche auf den Validierungsdaten prüfen.
8. Nur den Checkpoint mit dem besten Validierungsverlust speichern.
9. Nach fünf Epochen ohne Verbesserung frühzeitig stoppen.

Der Checkpoint enthält:

```text
model_state_dict
class_names
image_size
architecture
epoch
validation_loss
```

Zusätzlich entstehen:

```text
<modell>.training.csv
<modell>.training.png
```

Die CSV enthält Verlust und Genauigkeit pro Epoche. Das PNG zeigt den Verlauf
des Trainings- und Validierungsverlusts.

## export.py

`export_all` sucht alle `models/*.pt` Dateien.

`export_onnx` liest Architektur, Klassen und Bildgröße aus dem Checkpoint. Es
erzeugt das passende PyTorch-Modell erneut, lädt die Gewichte und exportiert es
mit ONNX Opset 18.

Der Dynamo-Exporter wird verwendet, weil der alte Exporter das adaptive Pooling
von AlexNet bei einer Eingabegröße von 128 nicht unterstützt.

Das ONNX-Modell wird als einzelne Datei gespeichert. Die Gewichte werden nicht
in eine zusätzliche `.onnx.data` Datei ausgelagert.

Die Ein- und Ausgabe des aktuellen RGB-Modells sind:

```text
Eingabe: images, Float32, Form [1, 3, 128, 128]
Ausgabe: logits, Float32, Form [1, 2]
```

Die Namen der Klassen stehen getrennt in `rgb.labels.txt`.

## classifier.py

`Classifier` sucht alle `.onnx` Dateien im Ordner `models`. Zu jeder Datei muss
eine gleichnamige `.labels.txt` existieren.

Vor einer normalen Vorhersage passiert Folgendes:

1. OpenCV-Bild von BGR nach RGB umwandeln.
2. Auf die Eingabegröße des ONNX-Modells skalieren.
3. Von HWC nach CHW umordnen.
4. Eine Batch-Dimension ergänzen.
5. Pixelwerte durch 255 teilen.
6. ONNX Runtime ausführen.
7. Index des größten Logits auswählen.
8. Index über die Labeldatei in einen Klassennamen umwandeln.

Eine ImageNet-Normalisierung wird nur angewendet, wenn eine Labeldatei als
vollständige Standard-ImageNet-Liste mit 1000 Einträgen erkannt wird. Das eigene
AlexNet mit zwei Klassen verwendet diese Normalisierung nicht.

## Live-Ablauf in camera.py

Die Kamera liest einen Frame nach dem anderen.

Für jeden Frame wird zuerst die Bewegung zum vorherigen Frame berechnet. Danach
werden Motion-Maske, Cluster und Tracks aktualisiert.

Wenn Tracks vorhanden sind, wird der erste erkannte Ausschnitt klassifiziert.
Zusätzlich wird das vollständige RGB-Bild klassifiziert. Die Ergebnisse werden
in den Kamerafenstern angezeigt.

Mit `q` endet die Schleife. Im `finally`-Block wird die Kamera immer freigegeben
und alle OpenCV-Fenster werden geschlossen.

## Wichtige aktuelle Einschränkung

Der `Classifier` gibt zurzeit dasselbe RGB-Eingabebild an jedes geladene
ONNX-Modell weiter. Das funktioniert für `rgb.onnx`.

Wenn später ein `foreground.onnx` trainiert wird, muss die Live-Pipeline dieses
Modell anhand seines Namens erkennen und ihm die Motion-Maske geben. Ohne diese
Erweiterung würde das Foreground-Modell in der Live-Kamera den falschen
Eingabetyp erhalten.

## Dateinamen und Überschreiben

Der Datasetordner bestimmt den Modellnamen. Deshalb schreiben verschiedene
Architekturen für dasselbe Dataset auf denselben Pfad.

Beispiel:

```text
python main.py train prokrastcnn
python main.py train alexnet
```

Beide Befehle verwenden für `data/rgb` den Pfad `models/rgb.pt`. Der zweite
Befehl überschreibt den ersten Checkpoint.

## Tests

Die Tests liegen im Ordner `tests`.

```powershell
python -m unittest discover -s tests -v
```

Sie prüfen unter anderem:

- Optical Flow und Motion-Masken.
- Clustering und Tracking.
- RGB- und Foreground-Aufbereitung.
- Hierarchische Klassen und reproduzierbare Datensplits.
- Ausgabeformen der Modelle.
- Kurzes Training und erneutes Laden eines Checkpoints.
