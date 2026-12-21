# MedScan Vision 2 | Package recognition lab

A local Python prototype for the MedScan Pro FYP. Build a labeled photo dataset, train a custom convolutional neural network or adapt MobileNetV2, compare validation curves, scan a package and export a TFLite model.

**Start with a trained model.** The 10 visual classes are Adol, Augmentin, Brufen, Catafast, Cataflam, Claritine, Flagyl, Glucophage, Motilium and Zyrtec. Each represents one package design from a research dataset. Pakistani-market designs have not been validated. Panadol is an OCR keyword only until you train your own model.

**Research use only.** This tool cannot confirm medicine identity, ingredients, dose, safety or authenticity. Copied boxes and new designs can mislead it. There is no DRAP connection or batch check. Never use a scan to make a medical decision.

![Scanner](docs/scan.png)

## First run on Windows

1. Extract the entire archive to a short, writable folder such as C:\Projects\MedScanVision. Open the folder containing START.bat in VS Code.
2. Use 64-bit Python 3.11 or 3.12. Your Python 3.11 installation should work. In the PowerShell terminal run `.\START.bat` or double-click START.bat.
3. First setup creates .venv and downloads TensorFlow, the OCR engine and other packages. Keep the internet connected and allow several minutes. Reserve several GB of free space. No API key or GPU is required.
4. The browser opens a 127.0.0.1 address. Copy the exact address from the terminal if the tab does not open. Leave the terminal running. After setup, the pretrained model, OCR and custom CNN work offline. MobileNetV2 needs a small ImageNet weight download on first use.
5. Stop with Ctrl+C in the terminal. Use the same launcher to return. For VS Code F5 after setup, install the Python and Python Debugger extensions.

## Try the trained model

- **Scan** opens with a real training photo. Click a thumbnail to try another. These examples illustrate the interface and are excluded from reported test scores. Green outlines locate recognized text, and bars rank the visual candidates. The first analysis loads the inference libraries and can take several seconds.
- **Webcam** asks the browser for camera access. Hold one complete package in the center without covering printed text. Click Capture for a still, or Live scan for repeated analyses. A live result describes the most recently processed frame, so pause before moving a box. Camera scans are not saved unless you choose to add and save the image.
- **Training** → **Real packages** → **Custom CNN** → 10–12 epochs → **Start training**. For comparison, select Compare both models. The app reads the fictional examples directly from `demo.zip` unless you regenerate a local `demo/` directory. The optional fictional demo has 240 generated photos, six simulated pack IDs per label, ten views per ID. The four thumbnails come from a separate set.
- **Evaluation** shows the selected model, macro F1, loss, accuracy, training and validation curves, confusion matrix and per-class metrics. The Flutter kit contains package.tflite, labels.txt, report.json, package_classifier.dart and FLUTTER.md. The Dart helper is an integration example for an existing app. A full Flutter application is outside this ZIP.

## Train with your own packaging

1. Get permission to use your photos. Do not include prescriptions, patient names or personal details. Use one front-facing package per image. Use separate classes for different strengths, dosage forms and recognizable variants.
2. Choose Dataset → My photos. Enter a short label exactly as printed, such as Panadol. Use more specific text if you collect multiple variants. The text check looks for the entire label.
3. Select at least 5 different photos and click Save to my dataset. Or click Capture 30 photos with webcam, vary the angle and review the saved frames. Skip the ID for practice. If you see zero saved, check the skipped count. Reuploading the same picture or renaming it will not create a new example.
4. Repeat for a second label using different pictures, for example Brufen. The minimum is 10 total pictures with 5 per label. Go to Training → My photos → Custom CNN → Start training. A small dataset checks the software only. A webcam burst can contain nearly identical views and give misleadingly high scores.
5. For grouped evaluation give each physical pack a unique ID per label, and keep it for every view. With at least 3 IDs for every label and 5 photos per ID, all assigned, the app automatically switches to grouped testing. Otherwise it uses a practice split by image. For stronger research collect many independent boxes across devices, backgrounds and batches. Set aside a separate untouched collection.
6. Select Latest training run in Scan. Personal models learn only the labels in My photos. They stay separate from the bundled model. Dashboard runs are archived under private/runs and listed by timestamp. The command line replaces private/active only. Train in one process at a time.
7. Use Dataset → My photos and expand each label to review or remove individual photos. Removing a photo does not untrain a model. Retrain before reusing it. Exit the app before backing up or moving private/. Never publish that directory or unreviewed custom model exports.

## Real photo experiment

Custom CNN reached validation macro F1 of 0.421 at epoch 24. MobileNetV2 reached validation macro F1 of 0.951 at epoch 21. After 24 epochs per model, the selected MobileNetV2 classified 57/60 held-out photos correctly (95.0%, macro F1 0.949). This is visual classification before the OCR gate.

The 260 photos come from six phones. Four phones provide training data, Samsung A30s provides validation and Samsung A50 provides testing. Physical pack independence is unknown. Results apply to these images only. Neither OCR accuracy nor rejection on unfamiliar brands is measured by these scores. Inspect docs/EXPERIMENT.md for a follow-up evaluation.

### Photo credits for the real package dataset
Esraa Abdelmaksoud, Ahmed Gadallah and Ahmed Asad (2022). Mobile-Captured Pharmaceutical Medication Packages, Mendeley Data, V1. https://doi.org/10.17632/bjy2svvmn8.1
Licensed under Creative Commons Attribution 4.0 International https://creativecommons.org/licenses/by/4.0/
Ten product folders selected. EXIF orientation applied, converted to RGB, resized within 640 pixels, metadata stripped, JPEG recompressed, renamed and grouped by camera. The full distribution includes real/manifest.csv. No affiliation or endorsement. Trademarks belong to their owners. The real model learns brand-level packaging appearance only. The same physical packages may appear in multiple splits. Market and authenticity are unverified. The demo and personal datasets are separate.

## Method and results

- Images are EXIF-oriented, converted to RGB and resized to 96 × 96 with values scaled into [0,1]. The classifier takes a single full image. It does not detect multiple products. OCR outlines come from RapidOCR.
- The custom grouped split shuffles pack IDs within each class using a fixed seed. Roughly 20% of packs go to validation and 20% to testing, with at least one each. Remaining packs are used for training. Rotation, brightness, zoom and contrast augmentation are training-only. Inverse-frequency weights address label imbalance.
- The custom network has three convolutional stages and a dense classification head. MobileNetV2 uses a frozen ImageNet backbone, dropout and a trainable softmax head. Each run selects the highest validation macro F1, breaking ties on lower validation loss. The selected checkpoint is evaluated on held-out photos.
- The separate synthetic 12-epoch comparison used 160 training, 40 validation and 40 test images. The custom CNN won and classified 40 of 40 synthetic test images correctly. The patterns are deliberately distinct and all were drawn by the same generator. This measures demo behavior only. Report your own independent results for real packaging.
- The status shows a possible match only if the top visual score reaches the chosen threshold, leads the runner-up by at least 0.15 and the text contains only that full class label among known labels. The default threshold of 0.75 is a heuristic. OCR is sensitive to printed order, cropping, spelling, faint text and language. The gate can miss unknown products, copied packaging and different strengths. Review all outcomes. The test metrics describe visual classification before OCR and rejection.
- Each export checks Keras against TFLite on up to eight test images. The exported network supplies visual scores only. The app’s text checks and rejection policy must be implemented separately on the phone. Compare desktop and phone results on the same photos.

![Model report](docs/evaluation.png)

## Files and developer commands

- app.py serves the FastAPI dashboard and routes. For the API schema visit /docs at the local address. All writes use the X-MedScan header with value local. The app is intended for a single trusted local user.
- dataset.py manages the SQLite catalog, duplicate checks and pack-based split. make_demo.py regenerates the fictional patterns. The included files are already prepared.
- train.py trains, selects and exports models. pretrained/ holds the real package model and starter/ holds the reference artifacts. mobile/ contains Dart integration code. static/ contains the UI. The .gitignore excludes the private dataset and environment.
- Training accepts up to 5,000 photos. Keep files under 12 MB each and 36 megapixels. Use a smaller dataset for low-memory systems.

Manual setup and tests from the project folder in Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest -v
.\.venv\Scripts\python.exe app.py
```

Optional command-line training after stopping the dashboard

```powershell
.\.venv\Scripts\python.exe train.py --real --method both --epochs 24
.\.venv\Scripts\python.exe train.py --method cnn --epochs 10
```

The second command needs your own collected photos. On Linux use python3.12 and .venv/bin/python. For Windows installation errors check the 64-bit Python version, free disk space, a short path, and the Microsoft Visual C++ x64 runtime. If the initial download fails, rerun START.bat. When the camera is blocked, use file upload or grant camera access to the current local address.
