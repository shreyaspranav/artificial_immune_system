"""
Artificial Immune System (AIS) for Email Spam Detection
Uses Negative Selection Algorithm (NSA) - mimics how the immune system
detects foreign antigens by generating detectors that don't match "self"
"""

import numpy as np
import re
from typing import List, Tuple, Dict, Optional
import json
import os

class PublicSpamKeywords:
    """Collections of spam keywords from various sources"""
    
    SPAMASSASSIN_KEYWORDS = [
        'free', 'cash', 'prize', 'winner', 'won', 'claim', 'bonus',
        'credit', 'loan', 'debt', 'mortgage', 'refinance', 'rates',
        'income', 'earn', 'profit', 'investment', 'million', 'billion',
        'dollars', 'payment', 'paypal', 'wire transfer', 'bank account',
        'urgent', 'act now', 'limited time', 'expire', 'today only',
        'don\'t delay', 'immediate', 'instant', 'hurry', 'fast',
        'quick', 'now', 'asap', 'last chance', 'deadline',
        'buy', 'order', 'shop', 'discount', 'sale', 'offer', 'deal',
        'cheap', 'lowest price', 'save', 'bargain', 'promotion',
        'special offer', 'exclusive', 'limited offer', 'clearance',
        'guarantee', 'guaranteed', 'no risk', 'risk free', 'money back',
        'satisfaction guaranteed', 'no obligation', 'free trial',
        'no credit card', 'no cost', 'absolutely free',
        'click here', 'click below', 'visit', 'follow this link',
        'subscribe', 'unsubscribe', 'opt out', 'remove', 'confirm',
        'viagra', 'cialis', 'pharmacy', 'pills', 'medication',
        'prescription', 'drug', 'weight loss', 'diet', 'enhancement',
        'lottery', 'sweepstakes', 'jackpot', 'selected', 'chosen',
        'lucky', 'congratulations', 'certified', 'official',
        'work from home', 'home based', 'extra income', 'make money',
        'business opportunity', 'mlm', 'network marketing',
        'dear friend', 'dear sir', 'valued customer', 'you have been',
        'this is not spam', 'legitimate', 'legal', 'comply',
        'unsub', 'opt-in', 'opt-out', 'double opt-in', 'mailing list',
        'bulk email', 'mass mail', 'advertisement', 'sponsored'
    ]
    
    PHISHING_KEYWORDS = [
        'verify', 'verify your account', 'confirm your identity',
        'suspended', 'locked', 'security alert', 'unusual activity',
        'update your information', 'validate', 'reactivate',
        'compromised', 'unauthorized access', 'reset password',
        'account verification', 'billing problem', 'payment failed'
    ]
    
    SCAM_KEYWORDS = [
        'prince', 'nigeria', 'inheritance', 'beneficiary',
        'transfer funds', 'confidential', 'business proposal',
        'urgent assistance', 'next of kin', 'diplomatic',
        'consignment', 'trunk box', 'atm card'
    ]
    
    @staticmethod
    def get_all_keywords() -> List[str]:
        """Get combined list of all spam keywords"""
        return (PublicSpamKeywords.SPAMASSASSIN_KEYWORDS +
                PublicSpamKeywords.PHISHING_KEYWORDS +
                PublicSpamKeywords.SCAM_KEYWORDS)

class EmailFeatureExtractor:
    """Extract numerical features from email text for AIS processing"""

    def __init__(self):
        self.spam_keywords = PublicSpamKeywords.get_all_keywords()

    def extract_features(self, email_text: str) -> np.ndarray:
        """Extract feature vector from email text"""
        if email_text is None:
            email_text = ""
        email_text = str(email_text)
        
        text_lower = email_text.lower()
        words = re.findall(r'\b\w+\b', text_lower)

        features = []

        features.append(min(len(email_text) / 5000, 1.0))

        if len(email_text) > 0:
            uppercase_ratio = sum(1 for c in email_text if c.isupper()) / len(email_text)
        else:
            uppercase_ratio = 0
        features.append(uppercase_ratio)

        special_chars = sum(1 for c in email_text if c in '!$%&*@#')
        features.append(min(special_chars / max(len(email_text), 1), 1.0))

        url_count = len(re.findall(r'http[s]?://|www\.', text_lower))
        features.append(min(url_count / 10, 1.0))

        exclaim_count = email_text.count('!')
        features.append(min(exclaim_count / max(len(words), 1), 1.0))

        dollar_count = email_text.count('$')
        features.append(min(dollar_count / 5, 1.0))

        num_groups = 10
        keywords_to_use = self.spam_keywords[:40] if len(self.spam_keywords) >= 40 else self.spam_keywords
        group_size = max(1, len(keywords_to_use) // num_groups)
        
        for i in range(num_groups):
            start_idx = i * group_size
            end_idx = min(start_idx + group_size, len(keywords_to_use))
            group = keywords_to_use[start_idx:end_idx]
            
            count = sum(1 for keyword in group if keyword in text_lower)
            features.append(min(count / max(len(group), 1), 1.0))

        if words:
            avg_word_len = sum(len(w) for w in words) / len(words)
            features.append(min(avg_word_len / 15, 1.0))
        else:
            features.append(0)

        num_count = sum(1 for c in email_text if c.isdigit())
        features.append(min(num_count / max(len(email_text), 1), 1.0))

        phone_pattern = bool(re.search(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', email_text))
        features.append(1.0 if phone_pattern else 0.0)

        if words:
            diversity = len(set(words)) / len(words)
        else:
            diversity = 0
        features.append(diversity)

        return np.array(features)


class NegativeSelectionDetector:
    """
    Negative Selection Algorithm (NSA) Detector

    Biological inspiration: T-cells in the immune system undergo negative selection
    where cells that react to self-antigens are eliminated. The remaining T-cells
    can detect foreign antigens (non-self).

    Implementation:
    1. Generate random detector vectors
    2. Remove detectors that match any "self" (legitimate email) patterns
    3. Use remaining detectors to identify "non-self" (spam)
    """

    def __init__(self, num_detectors: int = 100, feature_dim: int = 20,
                 detection_threshold: float = 0.3):
        self.num_detectors = num_detectors
        self.feature_dim = feature_dim
        self.detection_threshold = detection_threshold
        self.detectors: List[np.ndarray] = []
        self.feature_extractor = EmailFeatureExtractor()
        self.is_trained = False

    def _calculate_affinity(self, v1: np.ndarray, v2: np.ndarray) -> float:
        """Calculate affinity (similarity) between two vectors using Euclidean distance"""
        return np.sqrt(np.sum((v1 - v2) ** 2))

    def _matches_self(self, detector: np.ndarray, self_patterns: List[np.ndarray]) -> bool:
        """Check if detector matches any self pattern (legitimate email)"""
        for self_pattern in self_patterns:
            affinity = self._calculate_affinity(detector, self_pattern)
            if affinity < self.detection_threshold:
                return True
        return False

    def train(self, legitimate_emails: List[str], spam_emails: List[str] = None,
              max_self_samples: int = 2000):
        """
        Train the detector using negative selection

        Args:
            legitimate_emails: List of legitimate (non-spam) email texts
            spam_emails: Optional list of spam emails (used to refine detectors)
            max_self_samples: Maximum number of legitimate emails to use for training
        """
        print(f"Training Negative Selection Detector...")
        
        if len(legitimate_emails) > max_self_samples:
            print(f"Sampling {max_self_samples} legitimate emails from {len(legitimate_emails)}")
            indices = np.random.choice(len(legitimate_emails), max_self_samples, replace=False)
            legitimate_sample = [legitimate_emails[i] for i in indices]
        else:
            legitimate_sample = legitimate_emails
        
        print("Extracting features from legitimate emails...")
        self_patterns = [self.feature_extractor.extract_features(email)
                        for email in legitimate_sample]

        print("Generating detectors...")
        self.detectors = []
        attempts = 0
        max_attempts = self.num_detectors * 50

        while len(self.detectors) < self.num_detectors and attempts < max_attempts:
            candidate = np.random.uniform(0, 1, self.feature_dim)

            if not self._matches_self(candidate, self_patterns):
                self.detectors.append(candidate)

            attempts += 1
            
            if attempts % 1000 == 0 and len(self.detectors) < self.num_detectors:
                print(f"  Generated {len(self.detectors)}/{self.num_detectors} detectors "
                      f"(attempts: {attempts})")

        if spam_emails:
            print("Refining detectors using spam examples...")
            if len(spam_emails) > 1000:
                indices = np.random.choice(len(spam_emails), 1000, replace=False)
                spam_sample = [spam_emails[i] for i in indices]
            else:
                spam_sample = spam_emails
                
            spam_patterns = [self.feature_extractor.extract_features(email)
                           for email in spam_sample]
            self._refine_detectors(spam_patterns)

        self.is_trained = True
        print(f"Training complete: {len(self.detectors)} detectors generated")

    def _refine_detectors(self, spam_patterns: List[np.ndarray]):
        """Move detectors closer to known spam patterns (clonal selection inspiration)"""
        for i, detector in enumerate(self.detectors):
            min_dist = float('inf')
            nearest_spam = None
            for spam in spam_patterns:
                dist = self._calculate_affinity(detector, spam)
                if dist < min_dist:
                    min_dist = dist
                    nearest_spam = spam

            if nearest_spam is not None:
                self.detectors[i] = detector + 0.1 * (nearest_spam - detector)

    def detect(self, email_text: str) -> Tuple[bool, float, Dict]:
        """
        Detect if email is spam

        Returns:
            Tuple of (is_spam, confidence, details)
        """
        if not self.is_trained:
            raise ValueError("Detector not trained. Call train() first.")

        features = self.feature_extractor.extract_features(email_text)

        matches = 0
        min_affinity = float('inf')

        for detector in self.detectors:
            affinity = self._calculate_affinity(features, detector)
            min_affinity = min(min_affinity, affinity)
            if affinity < self.detection_threshold:
                matches += 1

        match_ratio = matches / len(self.detectors) if self.detectors else 0

        is_spam = match_ratio > 0.15
        confidence = min(match_ratio * 3, 1.0)

        details = {
            'feature_vector': features.tolist(),
            'detector_matches': matches,
            'total_detectors': len(self.detectors),
            'match_ratio': match_ratio,
            'min_affinity': min_affinity
        }

        return is_spam, confidence, details
    
    def evaluate(self, test_data: List[Tuple[str, int]]) -> Dict:
        """Evaluate detector on test data"""
        print("Evaluating Negative Selection Detector...")
        
        true_pos = 0
        true_neg = 0
        false_pos = 0
        false_neg = 0
        
        for text, true_label in test_data:
            is_spam, confidence, _ = self.detect(text)
            predicted_label = 1 if is_spam else 0
            
            if true_label == 1 and predicted_label == 1:
                true_pos += 1
            elif true_label == 0 and predicted_label == 0:
                true_neg += 1
            elif true_label == 0 and predicted_label == 1:
                false_pos += 1
            elif true_label == 1 and predicted_label == 0:
                false_neg += 1
        
        accuracy = (true_pos + true_neg) / len(test_data) if len(test_data) > 0 else 0
        precision = true_pos / (true_pos + false_pos) if (true_pos + false_pos) > 0 else 0
        recall = true_pos / (true_pos + false_neg) if (true_pos + false_neg) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        results = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'true_positives': true_pos,
            'true_negatives': true_neg,
            'false_positives': false_pos,
            'false_negatives': false_neg
        }
        
        print(f"Results: Accuracy={accuracy:.3f}, Precision={precision:.3f}, "
              f"Recall={recall:.3f}, F1={f1:.3f}")
        
        return results

    def save_model(self, filepath: str):
        """Save trained model to file"""
        model_data = {
            'detectors': [d.tolist() for d in self.detectors],
            'num_detectors': self.num_detectors,
            'feature_dim': self.feature_dim,
            'detection_threshold': self.detection_threshold,
            'is_trained': self.is_trained
        }
        with open(filepath, 'w') as f:
            json.dump(model_data, f)

    def load_model(self, filepath: str):
        """Load trained model from file"""
        with open(filepath, 'r') as f:
            model_data = json.load(f)

        self.detectors = [np.array(d) for d in model_data['detectors']]
        self.num_detectors = model_data['num_detectors']
        self.feature_dim = model_data['feature_dim']
        self.detection_threshold = model_data['detection_threshold']
        self.is_trained = model_data['is_trained']


class ClonalSelectionDetector:
    """
    Clonal Selection Algorithm for spam detection

    Biological inspiration: When B-cells recognize an antigen, they undergo
    clonal expansion and affinity maturation to produce better antibodies.

    Implementation:
    1. Initialize antibody population
    2. For each training sample, select antibodies with highest affinity
    3. Clone and mutate selected antibodies
    4. Replace worst antibodies with mutated clones
    """

    def __init__(self, population_size: int = 50, feature_dim: int = 20,
                 clone_factor: int = 5, mutation_rate: float = 0.1):
        self.population_size = population_size
        self.feature_dim = feature_dim
        self.clone_factor = clone_factor
        self.mutation_rate = mutation_rate
        self.antibodies: List[Tuple[np.ndarray, int]] = []
        self.feature_extractor = EmailFeatureExtractor()
        self.is_trained = False

    def _affinity(self, v1: np.ndarray, v2: np.ndarray) -> float:
        """Calculate affinity (inverse of distance)"""
        dist = np.sqrt(np.sum((v1 - v2) ** 2))
        return 1 / (1 + dist)

    def _mutate(self, antibody: np.ndarray, rate: float) -> np.ndarray:
        """Apply hypermutation to antibody"""
        mutated = antibody.copy()
        for i in range(len(mutated)):
            if np.random.random() < rate:
                mutated[i] += np.random.normal(0, 0.1)
                mutated[i] = np.clip(mutated[i], 0, 1)
        return mutated

    def train(self, legitimate_emails: List[str], spam_emails: List[str],
              generations: int = 50, max_samples_per_class: int = 1000):
        """
        Train using clonal selection
        
        Args:
            legitimate_emails: List of legitimate email texts
            spam_emails: List of spam email texts
            generations: Number of evolution generations
            max_samples_per_class: Maximum samples per class to use
        """
        print(f"Training Clonal Selection Detector...")
        
        if len(legitimate_emails) > max_samples_per_class:
            print(f"Sampling {max_samples_per_class} legitimate emails from {len(legitimate_emails)}")
            indices = np.random.choice(len(legitimate_emails), max_samples_per_class, replace=False)
            legitimate_emails = [legitimate_emails[i] for i in indices]
            
        if len(spam_emails) > max_samples_per_class:
            print(f"Sampling {max_samples_per_class} spam emails from {len(spam_emails)}")
            indices = np.random.choice(len(spam_emails), max_samples_per_class, replace=False)
            spam_emails = [spam_emails[i] for i in indices]
        
        print("Extracting features...")
        legitimate_features = [(self.feature_extractor.extract_features(e), 0)
                              for e in legitimate_emails]
        spam_features = [(self.feature_extractor.extract_features(e), 1)
                        for e in spam_emails]

        all_samples = legitimate_features + spam_features

        self.antibodies = []
        for features, label in all_samples[:self.population_size]:
            self.antibodies.append((features.copy(), label))

        while len(self.antibodies) < self.population_size:
            random_sample = all_samples[np.random.randint(len(all_samples))]
            mutated = self._mutate(random_sample[0], 0.3)
            self.antibodies.append((mutated, random_sample[1]))

        print(f"Evolving antibodies for {generations} generations...")
        for gen in range(generations):
            np.random.shuffle(all_samples)

            for antigen, label in all_samples:
                affinities = [(i, self._affinity(ab[0], antigen))
                             for i, ab in enumerate(self.antibodies)]
                affinities.sort(key=lambda x: x[1], reverse=True)

                top_n = min(5, len(affinities))
                clones = []
                for i in range(top_n):
                    idx = affinities[i][0]
                    for _ in range(self.clone_factor):
                        mut_rate = self.mutation_rate / (affinities[i][1] + 0.1)
                        clone = self._mutate(self.antibodies[idx][0], mut_rate)
                        clones.append((clone, label))

                for clone in clones[:3]:
                    worst_idx = affinities[-1][0]
                    if self._affinity(clone[0], antigen) > affinities[-1][1]:
                        self.antibodies[worst_idx] = clone
            
            if (gen + 1) % 10 == 0:
                print(f"  Generation {gen + 1}/{generations} complete")

        self.is_trained = True
        print(f"Clonal selection training complete: {len(self.antibodies)} antibodies")

    def detect(self, email_text: str) -> Tuple[bool, float, Dict]:
        """Detect if email is spam"""
        if not self.is_trained:
            raise ValueError("Detector not trained")

        features = self.feature_extractor.extract_features(email_text)

        affinities = [(self._affinity(ab[0], features), ab[1])
                     for ab in self.antibodies]
        affinities.sort(key=lambda x: x[0], reverse=True)

        k = min(10, len(affinities))
        spam_votes = sum(1 for i in range(k) if affinities[i][1] == 1)

        is_spam = spam_votes > k / 2
        confidence = spam_votes / k

        details = {
            'feature_vector': features.tolist(),
            'spam_votes': spam_votes,
            'total_votes': k,
            'top_affinity': affinities[0][0] if affinities else 0
        }

        return is_spam, confidence, details
    
    def evaluate(self, test_data: List[Tuple[str, int]]) -> Dict:
        """Evaluate detector on test data"""
        print("Evaluating Clonal Selection Detector...")
        
        true_pos = 0
        true_neg = 0
        false_pos = 0
        false_neg = 0
        
        for text, true_label in test_data:
            is_spam, confidence, _ = self.detect(text)
            predicted_label = 1 if is_spam else 0
            
            if true_label == 1 and predicted_label == 1:
                true_pos += 1
            elif true_label == 0 and predicted_label == 0:
                true_neg += 1
            elif true_label == 0 and predicted_label == 1:
                false_pos += 1
            elif true_label == 1 and predicted_label == 0:
                false_neg += 1
        
        accuracy = (true_pos + true_neg) / len(test_data) if len(test_data) > 0 else 0
        precision = true_pos / (true_pos + false_pos) if (true_pos + false_pos) > 0 else 0
        recall = true_pos / (true_pos + false_neg) if (true_pos + false_neg) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        results = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'true_positives': true_pos,
            'true_negatives': true_neg,
            'false_positives': false_pos,
            'false_negatives': false_neg
        }
        
        print(f"Results: Accuracy={accuracy:.3f}, Precision={precision:.3f}, "
              f"Recall={recall:.3f}, F1={f1:.3f}")
        
        return results

    def save_model(self, filepath: str):
        """Save model to file"""
        model_data = {
            'antibodies': [(ab[0].tolist(), ab[1]) for ab in self.antibodies],
            'population_size': self.population_size,
            'feature_dim': self.feature_dim,
            'is_trained': self.is_trained
        }
        with open(filepath, 'w') as f:
            json.dump(model_data, f)

    def load_model(self, filepath: str):
        """Load model from file"""
        with open(filepath, 'r') as f:
            model_data = json.load(f)

        self.antibodies = [(np.array(ab[0]), ab[1]) for ab in model_data['antibodies']]
        self.population_size = model_data['population_size']
        self.feature_dim = model_data['feature_dim']
        self.is_trained = model_data['is_trained']