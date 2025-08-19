import librosa
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import mahalanobis
from scipy.stats import pearsonr
import os
import warnings
warnings.filterwarnings('ignore')

class VoiceFingerprint:
    def __init__(self):
        self.scaler = StandardScaler()
        self.reference_features = None
        
    def extract_comprehensive_features(self, file_path):
        """
        Extracts multiple complementary features for better voice discrimination.
        
        Args:
            file_path (str): Path to the audio file.
            
        Returns:
            dict: Dictionary containing various feature vectors or None if processing fails.
        """
        try:
            # Load audio with consistent sampling rate
            audio, sr = librosa.load(file_path, sr=22050)
            
            # Remove silence to focus on actual speech
            audio_trimmed, _ = librosa.effects.trim(audio, top_db=20)
            
            if len(audio_trimmed) < sr * 0.5:  # Less than 0.5 seconds
                print(f"Warning: Audio too short in {file_path}")
                return None
            
            features = {}
            
            # 1. MFCCs (Mel-frequency cepstral coefficients) - spectral shape
            mfccs = librosa.feature.mfcc(y=audio_trimmed, sr=sr, n_mfcc=13)
            features['mfcc_mean'] = np.mean(mfccs, axis=1)
            features['mfcc_std'] = np.std(mfccs, axis=1)
            features['mfcc_delta'] = np.mean(librosa.feature.delta(mfccs), axis=1)
            
            # 2. Fundamental frequency (pitch) characteristics
            f0 = librosa.yin(audio_trimmed, fmin=50, fmax=400)
            f0_clean = f0[f0 > 0]  # Remove unvoiced segments
            if len(f0_clean) > 0:
                features['f0_mean'] = np.mean(f0_clean)
                features['f0_std'] = np.std(f0_clean)
                features['f0_median'] = np.median(f0_clean)
                features['f0_range'] = np.max(f0_clean) - np.min(f0_clean)
            else:
                features['f0_mean'] = features['f0_std'] = 0
                features['f0_median'] = features['f0_range'] = 0
            
            # 3. Spectral features
            spectral_centroids = librosa.feature.spectral_centroid(y=audio_trimmed, sr=sr)[0]
            features['spectral_centroid_mean'] = np.mean(spectral_centroids)
            features['spectral_centroid_std'] = np.std(spectral_centroids)
            
            spectral_rolloff = librosa.feature.spectral_rolloff(y=audio_trimmed, sr=sr)[0]
            features['spectral_rolloff_mean'] = np.mean(spectral_rolloff)
            
            spectral_bandwidth = librosa.feature.spectral_bandwidth(y=audio_trimmed, sr=sr)[0]
            features['spectral_bandwidth_mean'] = np.mean(spectral_bandwidth)
            
            # 4. Zero crossing rate (related to speech/noise characteristics)
            zcr = librosa.feature.zero_crossing_rate(audio_trimmed)[0]
            features['zcr_mean'] = np.mean(zcr)
            features['zcr_std'] = np.std(zcr)
            
            # 5. Chroma features (harmonic content)
            chroma = librosa.feature.chroma_stft(y=audio_trimmed, sr=sr)
            features['chroma_mean'] = np.mean(chroma, axis=1)
            
            # 6. Formant-related features (using LPC)
            try:
                # Linear Predictive Coding coefficients
                lpc_coeffs = librosa.lpc(audio_trimmed, order=12)
                features['lpc'] = lpc_coeffs[1:]  # Exclude the first coefficient
            except:
                features['lpc'] = np.zeros(12)
            
            return features
            
        except Exception as e:
            print(f"Error processing {file_path}: {e}")
            return None
    
    def features_to_vector(self, features_dict):
        """Convert feature dictionary to a single vector."""
        if features_dict is None:
            return None
            
        vector = []
        
        # Add features in a consistent order
        vector.extend(features_dict['mfcc_mean'])
        vector.extend(features_dict['mfcc_std'])
        vector.extend(features_dict['mfcc_delta'])
        
        vector.extend([
            features_dict['f0_mean'],
            features_dict['f0_std'],
            features_dict['f0_median'],
            features_dict['f0_range']
        ])
        
        vector.extend([
            features_dict['spectral_centroid_mean'],
            features_dict['spectral_centroid_std'],
            features_dict['spectral_rolloff_mean'],
            features_dict['spectral_bandwidth_mean']
        ])
        
        vector.extend([
            features_dict['zcr_mean'],
            features_dict['zcr_std']
        ])
        
        vector.extend(features_dict['chroma_mean'])
        vector.extend(features_dict['lpc'])
        
        return np.array(vector)
    
    def calculate_similarity_metrics(self, ref_vector, test_vector):
        """Calculate multiple similarity metrics for robust comparison."""
        if ref_vector is None or test_vector is None:
            return None
        
        # Ensure vectors are the same length
        min_len = min(len(ref_vector), len(test_vector))
        ref_vector = ref_vector[:min_len]
        test_vector = test_vector[:min_len]
        
        # Normalize vectors
        ref_norm = (ref_vector - np.mean(ref_vector)) / (np.std(ref_vector) + 1e-8)
        test_norm = (test_vector - np.mean(test_vector)) / (np.std(test_vector) + 1e-8)
        
        metrics = {}
        
        # 1. Cosine similarity
        cosine_sim = cosine_similarity([ref_norm], [test_norm])[0][0]
        metrics['cosine_similarity'] = cosine_sim
        
        # 2. Euclidean distance (converted to similarity)
        euclidean_dist = euclidean_distances([ref_norm], [test_norm])[0][0]
        euclidean_sim = 1 / (1 + euclidean_dist)
        metrics['euclidean_similarity'] = euclidean_sim
        
        # 3. Pearson correlation
        try:
            pearson_corr, _ = pearsonr(ref_norm, test_norm)
            if np.isnan(pearson_corr):
                pearson_corr = 0
            metrics['pearson_correlation'] = pearson_corr
        except:
            metrics['pearson_correlation'] = 0
        
        # 4. Combined weighted score
        # Weight the metrics based on their reliability for voice comparison
        weights = {
            'cosine_similarity': 0.4,
            'euclidean_similarity': 0.3,
            'pearson_correlation': 0.3
        }
        
        combined_score = sum(metrics[key] * weights[key] for key in weights.keys())
        metrics['combined_score'] = combined_score
        
        return metrics
    
    def compare_voices(self, reference_path, evidence_path):
        """Compare two voice samples and return detailed similarity analysis."""
        print(f"\nAnalyzing: {os.path.basename(evidence_path)}")
        
        # Extract features
        ref_features = self.extract_comprehensive_features(reference_path)
        evidence_features = self.extract_comprehensive_features(evidence_path)
        
        if ref_features is None or evidence_features is None:
            print("Could not process one or both audio files.")
            return None
        
        # Convert to vectors
        ref_vector = self.features_to_vector(ref_features)
        evidence_vector = self.features_to_vector(evidence_features)
        
        # Calculate similarities
        metrics = self.calculate_similarity_metrics(ref_vector, evidence_vector)
        
        if metrics is None:
            print("Could not calculate similarity metrics.")
            return None
        
        # Display detailed results
        print(f"Cosine Similarity: {metrics['cosine_similarity']:.4f}")
        print(f"Euclidean Similarity: {metrics['euclidean_similarity']:.4f}")
        print(f"Pearson Correlation: {metrics['pearson_correlation']:.4f}")
        print(f"Combined Score: {metrics['combined_score']:.4f}")
        
        # More conservative thresholds
        combined_score = metrics['combined_score']
        
        if combined_score > 0.85:
            confidence = "HIGH"
            result = "LIKELY MATCH"
            symbol = "✅"
        elif combined_score > 0.75:
            confidence = "MEDIUM"
            result = "POSSIBLE MATCH"
            symbol = "🤔"
        elif combined_score > 0.65:
            confidence = "LOW"
            result = "WEAK SIMILARITY"
            symbol = "⚠️"
        else:
            confidence = "VERY LOW"
            result = "LIKELY NOT A MATCH"
            symbol = "❌"
        
        print(f"{symbol} Result: {result} (Confidence: {confidence})")
        
        # Additional pitch-based analysis for speaker identity
        ref_f0_mean = ref_features['f0_mean']
        evidence_f0_mean = evidence_features['f0_mean']
        
        if ref_f0_mean > 0 and evidence_f0_mean > 0:
            pitch_diff = abs(ref_f0_mean - evidence_f0_mean)
            pitch_ratio = max(ref_f0_mean, evidence_f0_mean) / min(ref_f0_mean, evidence_f0_mean)
            
            print(f"Pitch Analysis - Ref: {ref_f0_mean:.1f}Hz, Evidence: {evidence_f0_mean:.1f}Hz")
            print(f"Pitch Difference: {pitch_diff:.1f}Hz, Ratio: {pitch_ratio:.2f}")
            
            if pitch_ratio > 1.3:  # Significant pitch difference
                print("⚠️  Warning: Significant pitch difference detected")
        
        return metrics


def main():
    # Initialize the voice fingerprint system
    vf = VoiceFingerprint()
    
    # Define the directory where your audio samples are stored
    AUDIO_DIR = "audio_samples"
    
    # The reference voice sample
    reference_audio_path = os.path.join(AUDIO_DIR, "reference_suspect.wav")
    
    # Evidence files to compare
    evidence_audio_paths = [
        os.path.join(AUDIO_DIR, "evidence_call_1.wav"),
        os.path.join(AUDIO_DIR, "evidence_call_2.wav"),
        os.path.join(AUDIO_DIR, "evidence_call_3.wav"),
        os.path.join(AUDIO_DIR, "control_voice.wav")
    ]
    
    # Check if reference file exists
    if not os.path.exists(reference_audio_path):
        print(f"Reference file not found: {reference_audio_path}")
        return
    
    print(f"Processing reference audio: {os.path.basename(reference_audio_path)}")
    print("=" * 50)
    
    # Compare each evidence file
    results = []
    for evidence_path in evidence_audio_paths:
        if not os.path.exists(evidence_path):
            print(f"SKIPPING: File not found at {evidence_path}")
            continue
        
        result = vf.compare_voices(reference_audio_path, evidence_path)
        if result:
            results.append((evidence_path, result))
        
        print("-" * 40)
    
    # Summary
    print("\n" + "=" * 50)
    print("SUMMARY")
    print("=" * 50)
    
    for evidence_path, metrics in results:
        filename = os.path.basename(evidence_path)
        score = metrics['combined_score']
        print(f"{filename:25} | Combined Score: {score:.4f}")


if __name__ == "__main__":
    main()