# Voice Comparison and Analysis System

A sophisticated forensic voice analysis tool that compares audio samples to determine speaker similarity using advanced audio processing and machine learning techniques.

## 🎯 Overview

This project implements a comprehensive voice fingerprinting system that extracts multiple audio features from voice samples and performs detailed similarity analysis. It's designed for forensic applications where voice identification and comparison are critical.

## ✨ Features

### Advanced Audio Feature Extraction
- **MFCC (Mel-Frequency Cepstral Coefficients)** - Spectral shape analysis
- **Fundamental Frequency (F0) Analysis** - Pitch characteristics and patterns
- **Spectral Features** - Centroid, rolloff, and bandwidth analysis
- **Zero Crossing Rate** - Speech/noise discrimination
- **Chroma Features** - Harmonic content analysis
- **Linear Predictive Coding (LPC)** - Formant-related features

### Multiple Similarity Metrics
- **Cosine Similarity** - Vector angle comparison
- **Euclidean Distance** - Geometric distance measurement
- **Pearson Correlation** - Statistical relationship analysis
- **Combined Weighted Score** - Comprehensive similarity assessment

### Intelligent Analysis
- Automatic silence removal and audio trimming
- Robust error handling for various audio formats
- Conservative confidence thresholds for reliable results
- Pitch analysis with deviation warnings
- Detailed reporting with visual indicators

## 🛠️ Installation

### Prerequisites
- Python 3.7 or higher
- Required Python packages (install using pip):

```bash
pip install librosa numpy scikit-learn scipy
```

### System Requirements
- Windows/Linux/macOS
- At least 4GB RAM
- Audio files in supported formats (.wav, .mp3, .flac, etc.)

## 📁 Project Structure

```
voice_comparison/
├── voice_comparision.py      # Main analysis script
├── audio_samples/            # Audio files directory
│   ├── reference_suspect.wav # Reference voice sample
│   ├── evidence_call_1.wav   # Evidence sample 1
│   ├── evidence_call_2.wav   # Evidence sample 2
│   ├── evidence_call_3.wav   # Evidence sample 3
│   ├── control_voice.wav     # Control sample
│   └── control_voice2.wav    # Additional control sample
└── README.md                 # This file
```

## 🚀 Usage

### Basic Usage

1. **Prepare Audio Files**: Place your audio samples in the `audio_samples/` directory
2. **Set Reference**: Ensure `reference_suspect.wav` is your reference voice sample
3. **Run Analysis**:

```bash
python voice_comparision.py
```

### Expected Output

The system provides detailed analysis for each comparison:

```
Processing reference audio: reference_suspect.wav
==================================================

Analyzing: evidence_call_1.wav
Cosine Similarity: 0.8234
Euclidean Similarity: 0.7891
Pearson Correlation: 0.8156
Combined Score: 0.8094
✅ Result: LIKELY MATCH (Confidence: HIGH)
Pitch Analysis - Ref: 182.3Hz, Evidence: 178.9Hz
Pitch Difference: 3.4Hz, Ratio: 1.02
```

### Confidence Levels

| Combined Score | Confidence | Result | Symbol |
|----------------|------------|---------|---------|
| > 0.85 | HIGH | LIKELY MATCH | ✅ |
| > 0.75 | MEDIUM | POSSIBLE MATCH | 🤔 |
| > 0.65 | LOW | WEAK SIMILARITY | ⚠️ |
| ≤ 0.65 | VERY LOW | LIKELY NOT A MATCH | ❌ |

## 🔬 Technical Details

### Feature Extraction Process

1. **Audio Preprocessing**:
   - Standardized sampling rate (22,050 Hz)
   - Silence trimming (top_db=20)
   - Minimum duration validation (0.5 seconds)

2. **Feature Categories**:
   - **Spectral**: MFCC coefficients with delta features
   - **Prosodic**: F0 statistics (mean, std, median, range)
   - **Quality**: Spectral centroid, rolloff, bandwidth
   - **Temporal**: Zero crossing rate analysis
   - **Harmonic**: Chroma feature vectors
   - **Predictive**: Linear predictive coding coefficients

3. **Similarity Calculation**:
   - Vector normalization (z-score)
   - Multiple distance metrics
   - Weighted combination for final score

### Algorithm Reliability

- **Strengths**: Multiple complementary features, robust normalization, conservative thresholds
- **Limitations**: Performance varies with audio quality, background noise, and recording conditions
- **Best Practices**: Use high-quality recordings, consistent recording environments

## 📊 Applications

- **Forensic Analysis**: Criminal investigations and legal proceedings
- **Speaker Verification**: Identity confirmation systems
- **Audio Authentication**: Detecting manipulated or synthesized speech
- **Research**: Voice biometrics and speaker recognition studies

## ⚠️ Important Notes

### Legal and Ethical Considerations
- This tool is for educational and research purposes
- Forensic applications should be conducted by qualified professionals
- Results should be interpreted alongside other evidence
- Consider privacy and consent requirements for voice analysis

### Technical Limitations
- Performance depends on audio quality and recording conditions
- Not suitable as the sole evidence in legal proceedings
- Requires careful interpretation of similarity scores
- May produce false positives/negatives with poor quality audio

## 🤝 Contributing

Contributions are welcome! Areas for improvement:
- Additional feature extraction methods
- Alternative similarity metrics
- GUI interface development
- Performance optimization
- Documentation enhancements

## 📜 License

This project is open source and available under the [MIT License](LICENSE).

## 📧 Contact

For questions, suggestions, or collaborations, please open an issue on GitHub.

---

**Disclaimer**: This tool is designed for educational and research purposes. For forensic applications, please consult with qualified audio forensics experts and consider the legal requirements in your jurisdiction.
