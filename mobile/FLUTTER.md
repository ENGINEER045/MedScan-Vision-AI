# MedScan Pro integration example

This kit is for an existing Flutter app. The classifier produces an ordered list of visual candidates. The OCR check and rejection rules are in the Python application and are **not** part of the TFLite file.

1. In your Flutter project run `flutter pub add tflite_flutter image`. Use compatible versions for your Flutter SDK. Follow the native installation instructions for the chosen TensorFlow Lite plugin.
2. Copy package.tflite and labels.txt from the same export to assets/medscan/. Add that directory to the assets list under the existing flutter key in pubspec.yaml.
3. Put package_classifier.dart in lib/. Import it where you handle an image from the camera or gallery.

```dart
final classifier = await PackageClassifier.load();
try {
  final matches = classifier.rank(await selectedXFile.readAsBytes());
  for (final item in matches) {
    debugPrint('Candidate ${item.label} score ${item.score}');
  }
} finally {
  classifier.dispose();
}
```

For a real app, reuse the classifier and dispose it with your provider. Move heavy work off the UI thread. On-device image resizing can differ slightly from Pillow. Test on your target hardware before integrating. Use your own OCR component to compare the full text and defer conflicting, unfamiliar or ambiguous packages for manual review. Never present a visual score as an authenticity or clinical result.
