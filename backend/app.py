"""
Flask API for Email Spam Detection using Artificial Immune System
"""

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import os
import sys
from typing import List, Tuple, Dict, Optional
import numpy as np

from ais_detector import NegativeSelectionDetector, ClonalSelectionDetector

DATASET_SAMPLE_SIZE = 2000
NS_NUM_DETECTORS = 1000
NS_DETECTION_THRESHOLD = 0.3
CS_POPULATION_SIZE = 100
CS_CLONE_FACTOR = 5
CS_MUTATION_RATE = 0.1
CS_GENERATIONS = 100

app = Flask(__name__, static_folder='../frontend')
CORS(app)

negative_selection_detector = None
clonal_selection_detector = None
MODEL_DIR = os.path.join(os.path.dirname(__file__), 'models')

class DatasetLoader:
    """Load and prepare datasets for training"""
    
    @staticmethod
    def load_huggingface_dataset(dataset_name: str = "yxzwayne/email-spam-10k",
                                 sample_size: Optional[int] = None,
                                 train_split: float = 0.7,
                                 val_split: float = 0.15,
                                 random_seed: int = 42,
                                 balance_classes: bool = True) -> Dict[str, List[Tuple[str, int]]]:
        """
        Load dataset from HuggingFace
        
        Args:
            dataset_name: HuggingFace dataset identifier
            sample_size: Number of samples to use per class if balance_classes=True, 
                        total samples if balance_classes=False (None for all)
            train_split: Proportion of data for training
            val_split: Proportion of data for validation
            random_seed: Random seed for reproducibility
            balance_classes: If True, ensures equal number of spam and legitimate emails
            
        Returns:
            Dictionary with 'train', 'val', 'test' splits as list of (text, label) tuples
        """
        try:
            from datasets import load_dataset
        except ImportError:
            raise ImportError("Please install datasets: pip install datasets")
        
        print(f"Loading dataset: {dataset_name}")
        dataset = load_dataset(dataset_name)
        
        if 'train' in dataset:
            data = dataset['train']
        else:
            data = dataset[list(dataset.keys())[0]]
        
        texts = data['text']
        labels = data['is_spam']
        
        np.random.seed(random_seed)
        
        if balance_classes:
            legitimate_data = [(text, label) for text, label in zip(texts, labels) if label == 0]
            spam_data = [(text, label) for text, label in zip(texts, labels) if label == 1]
            
            print(f"Original distribution: {len(legitimate_data)} legitimate, {len(spam_data)} spam")
            
            if sample_size is not None:
                samples_per_class = sample_size
            else:
                samples_per_class = min(len(legitimate_data), len(spam_data))
            
            if len(legitimate_data) > samples_per_class:
                legitimate_indices = np.random.choice(len(legitimate_data), samples_per_class, replace=False)
                legitimate_data = [legitimate_data[i] for i in legitimate_indices]
            
            if len(spam_data) > samples_per_class:
                spam_indices = np.random.choice(len(spam_data), samples_per_class, replace=False)
                spam_data = [spam_data[i] for i in spam_indices]
            
            all_data = legitimate_data + spam_data
            print(f"Balanced dataset: {len(legitimate_data)} legitimate, {len(spam_data)} spam (Total: {len(all_data)})")
        else:
            all_data = list(zip(texts, labels))
            
            if sample_size is not None and sample_size < len(all_data):
                indices = np.random.choice(len(all_data), sample_size, replace=False)
                all_data = [all_data[i] for i in indices]
                print(f"Sampled {sample_size} emails from dataset")
        
        np.random.shuffle(all_data)
        
        n = len(all_data)
        train_end = int(n * train_split)
        val_end = int(n * (train_split + val_split))
        
        splits = {
            'train': all_data[:train_end],
            'val': all_data[train_end:val_end],
            'test': all_data[val_end:]
        }
        
        print(f"Dataset loaded: {len(splits['train'])} train, "
              f"{len(splits['val'])} val, {len(splits['test'])} test samples")
        
        for split_name, split_data in splits.items():
            spam_count = sum(1 for _, label in split_data if label == 1)
            legit_count = len(split_data) - spam_count
            print(f"  {split_name}: {legit_count} legitimate, {spam_count} spam")
        
        return splits
    
    @staticmethod
    def separate_by_label(data: List[Tuple[str, int]]) -> Tuple[List[str], List[str]]:
        """Separate data into legitimate and spam lists"""
        legitimate = [text for text, label in data if label == 0]
        spam = [text for text, label in data if label == 1]
        return legitimate, spam

def initialize_detectors():
    """Initialize and train both detector types"""
    global negative_selection_detector, clonal_selection_detector

    os.makedirs(MODEL_DIR, exist_ok=True)

    ns_model_path = os.path.join(MODEL_DIR, 'negative_selection.json')
    cs_model_path = os.path.join(MODEL_DIR, 'clonal_selection.json')

    splits = DatasetLoader.load_huggingface_dataset(
        dataset_name="yxzwayne/email-spam-10k",
        sample_size=DATASET_SAMPLE_SIZE,
        train_split=0.7,
        val_split=0.15,
        random_seed=42
    )

    legitimate_train, spam_train = DatasetLoader.separate_by_label(splits['train'])

    negative_selection_detector = NegativeSelectionDetector(
        num_detectors=NS_NUM_DETECTORS,
        detection_threshold=NS_DETECTION_THRESHOLD
    )

    clonal_selection_detector = ClonalSelectionDetector(
        population_size=CS_POPULATION_SIZE,
        clone_factor=CS_CLONE_FACTOR,
        mutation_rate=CS_MUTATION_RATE
    )
    
    if not os.path.exists(ns_model_path):
        print("\n" + "="*60)
        print("Training Negative Selection Detector")
        print("="*60)
    
        negative_selection_detector.train(legitimate_train, spam_train)
        ns_results = negative_selection_detector.evaluate(splits['test'])
        print(f"Finished Training. Accuracy: {ns_results['accuracy']:.3f}")
    
        negative_selection_detector.save_model(ns_model_path)
    else:
        print("Loading Negative Selection model...")
        negative_selection_detector.load_model(ns_model_path)

    if not os.path.exists(cs_model_path):
        print("\n" + "="*60)
        print("Training Clonal Selection Detector")
        print("="*60)
        
        clonal_selection_detector.train(legitimate_train, spam_train, generations=CS_GENERATIONS)
        cs_results = clonal_selection_detector.evaluate(splits['test'])
        print(f"Finished Training. Accuracy: {cs_results['accuracy']:.3f}")
    
        clonal_selection_detector.save_model(cs_model_path)
    else:
        print("Loading Clonal Selection model...")
        clonal_selection_detector.load_model(cs_model_path)

    print("Both detectors ready!")

@app.route('/')
def serve_frontend():
    """Serve the main frontend page"""
    return send_from_directory(app.static_folder, 'index.html')


@app.route('/static/<path:path>')
def serve_static(path):
    """Serve static files"""
    return send_from_directory(os.path.join(app.static_folder, 'static'), path)


@app.route('/api/detect', methods=['POST'])
def detect_spam():
    """
    Detect if an email is spam

    Request body:
    {
        "email_text": "The email content to analyze",
        "algorithm": "negative_selection" | "clonal_selection" | "both"
    }
    """
    data = request.get_json()

    if not data or 'email_text' not in data:
        return jsonify({'error': 'Missing email_text in request body'}), 400

    email_text = data['email_text']
    algorithm = data.get('algorithm', 'both')

    results = {}

    try:
        if algorithm in ['negative_selection', 'both']:
            is_spam, confidence, details = negative_selection_detector.detect(email_text)
            results['negative_selection'] = {
                'is_spam': is_spam,
                'confidence': round(confidence * 100, 2),
                'details': {
                    'detector_matches': details['detector_matches'],
                    'total_detectors': details['total_detectors'],
                    'match_ratio': round(details['match_ratio'] * 100, 2)
                }
            }

        if algorithm in ['clonal_selection', 'both']:
            is_spam, confidence, details = clonal_selection_detector.detect(email_text)
            results['clonal_selection'] = {
                'is_spam': is_spam,
                'confidence': round(confidence * 100, 2),
                'details': {
                    'spam_votes': details['spam_votes'],
                    'total_votes': details['total_votes']
                }
            }

        if algorithm == 'both':
            ns_spam = results['negative_selection']['is_spam']
            cs_spam = results['clonal_selection']['is_spam']
            ns_conf = results['negative_selection']['confidence']
            cs_conf = results['clonal_selection']['confidence']

            combined_confidence = (ns_conf + cs_conf) / 2
            combined_verdict = ns_spam or cs_spam

            results['combined'] = {
                'is_spam': combined_verdict,
                'confidence': round(combined_confidence, 2),
                'verdict': 'SPAM' if combined_verdict else 'LEGITIMATE'
            }

        return jsonify(results)

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/retrain', methods=['POST'])
def retrain_models():
    """
    Retrain models with additional samples

    Request body:
    {
        "legitimate_emails": ["email1", "email2", ...],
        "spam_emails": ["spam1", "spam2", ...],
        "sample_size": 2000
    }
    """
    global negative_selection_detector, clonal_selection_detector

    data = request.get_json()

    legitimate = data.get('legitimate_emails', [])
    spam = data.get('spam_emails', [])
    sample_size = data.get('sample_size', 2000)

    if not legitimate and not spam:
        splits = DatasetLoader.load_huggingface_dataset(
            dataset_name="yxzwayne/email-spam-10k",
            sample_size=sample_size,
            train_split=0.7,
            val_split=0.15,
            random_seed=42
        )
        legitimate, spam = DatasetLoader.separate_by_label(splits['train'])

    try:
        negative_selection_detector = NegativeSelectionDetector(
            num_detectors=100,
            feature_dim=20,
            detection_threshold=0.3
        )
        negative_selection_detector.train(legitimate, spam)
        negative_selection_detector.save_model(
            os.path.join(MODEL_DIR, 'negative_selection.json')
        )

        clonal_selection_detector = ClonalSelectionDetector(
            population_size=50,
            feature_dim=20,
            clone_factor=5,
            mutation_rate=0.1
        )
        clonal_selection_detector.train(legitimate, spam, generations=50)
        clonal_selection_detector.save_model(
            os.path.join(MODEL_DIR, 'clonal_selection.json')
        )

        return jsonify({
            'success': True,
            'message': 'Models retrained successfully',
            'training_data': {
                'legitimate_count': len(legitimate),
                'spam_count': len(spam)
            }
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/info', methods=['GET'])
def get_info():
    """Get information about the AIS algorithms"""
    return jsonify({
        'algorithms': {
            'negative_selection': {
                'name': 'Negative Selection Algorithm (NSA)',
                'description': 'Inspired by T-cell maturation in the immune system. '
                              'Generates detectors that do not match "self" (legitimate emails), '
                              'then uses these detectors to identify "non-self" (spam).',
                'parameters': {
                    'num_detectors': negative_selection_detector.num_detectors if negative_selection_detector else 100,
                    'detection_threshold': negative_selection_detector.detection_threshold if negative_selection_detector else 0.3
                }
            },
            'clonal_selection': {
                'name': 'Clonal Selection Algorithm (CLONALG)',
                'description': 'Inspired by B-cell clonal expansion. Antibodies that match '
                              'antigens are cloned and mutated to produce better pattern matchers. '
                              'Uses affinity-based voting for classification.',
                'parameters': {
                    'population_size': clonal_selection_detector.population_size if clonal_selection_detector else 50,
                    'clone_factor': clonal_selection_detector.clone_factor if clonal_selection_detector else 5
                }
            }
        },
        'features_extracted': [
            'Email length',
            'Uppercase letter ratio',
            'Special character density',
            'URL count',
            'Exclamation mark density',
            'Dollar sign presence',
            'Spam keyword presence (10 feature groups)',
            'Average word length',
            'Number density',
            'Phone number patterns',
            'Word diversity'
        ]
    })


@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'models_loaded': {
            'negative_selection': negative_selection_detector is not None and negative_selection_detector.is_trained,
            'clonal_selection': clonal_selection_detector is not None and clonal_selection_detector.is_trained
        }
    })


if __name__ == '__main__':
    print("=" * 50)
    print("Email Spam Detection using Artificial Immune System")
    print("=" * 50)

    initialize_detectors()

    print("\nStarting server at http://localhost:5000")
    print("Open this URL in your browser to use the application")
    print("=" * 50)

    app.run(host='0.0.0.0', port=5000, debug=True)