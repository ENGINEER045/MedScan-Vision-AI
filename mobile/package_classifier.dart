// Flutter integration example. Provides visual candidates only.
import 'dart:typed_data';
import 'package:flutter/services.dart';
import 'package:image/image.dart' as img;
import 'package:tflite_flutter/tflite_flutter.dart';

class VisualMatch {
  final String label;
  final double score;
  const VisualMatch(this.label, this.score);
}

class PackageClassifier {
  final Interpreter _net;
  final List<String> labels;
  PackageClassifier._(this._net, this.labels);

  static Future<PackageClassifier> load() async {
    final raw = await rootBundle.loadString('assets/medscan/labels.txt');
    final labels = raw.split(RegExp(r'\r?\n')).where((s) => s.isNotEmpty).toList();
    final net = await Interpreter.fromAsset('assets/medscan/package.tflite');
    if (net.getOutputTensor(0).shape.last != labels.length) {
      net.close();
      throw StateError('Use labels and model from the same export.');
    }
    return PackageClassifier._(net, labels);
  }

  List<VisualMatch> rank(Uint8List photo) {
    final original = img.decodeImage(photo);
    if (original == null) throw FormatException('Unreadable photograph');
    final image = img.copyResize(img.bakeOrientation(original).convert(numChannels: 3, format: img.Format.uint8),
        width: 96, height: 96, interpolation: img.Interpolation.linear);
    final input = [List.generate(96, (y) => List.generate(96, (x) {
      final p = image.getPixel(x, y);
      return [p.r / 255.0, p.g / 255.0, p.b / 255.0];
    }))];
    final output = [List<double>.filled(labels.length, 0.0)];
    _net.run(input, output);
    final scores = List.generate(labels.length, (i) => VisualMatch(labels[i], output[0][i]));
    scores.sort((a,b) => b.score.compareTo(a.score));
    return scores.take(3).toList();
  }

  void dispose() => _net.close();
}
