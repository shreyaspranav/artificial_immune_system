# Email Spam Detection using Artificial Immune System

A web application that detects spam emails using bio-inspired Artificial Immune System (AIS) algorithms.

## Algorithms Implemented

### 1. Negative Selection Algorithm (NSA)
Inspired by T-cell maturation in the biological immune system:
- Generates random detector patterns
- Removes detectors that match "self" (legitimate emails)
- Uses remaining detectors to identify "non-self" (spam)

### 2. Clonal Selection Algorithm (CLONALG)
Inspired by B-cell clonal expansion:
- Maintains a population of antibody patterns
- Clones and mutates patterns that successfully identify spam
- Uses affinity-based voting for classification

## Features Extracted
The system extracts 20 features from each email:
- Email length (normalized)
- Uppercase letter ratio
- Special character density (!$%&*@#)
- URL count
- Exclamation mark density
- Dollar sign presence
- Spam keyword presence (10 feature groups)
- Average word length
- Number density
- Phone number patterns
- Word diversity

## Project Structure

```
ais_project/
├── backend/
│   ├── app.py              # Flask API server
│   ├── ais_detector.py     # AIS algorithms implementation
│   └── models/             # Saved trained models
├── frontend/
│   └── index.html          # Web interface
├── requirements.txt
└── README.md
```

## Setup Instructions

### Prerequisites
- Python 3.8 or higher
- pip (Python package manager)

### Installation

1. Navigate to the project directory:
   ```bash
   cd D:/dev/ais_project
   ```

2. Create a virtual environment (recommended):
   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Running the Application

1. Start the backend server:
   ```bash
   cd backend
   python app.py
   ```

2. Open your browser and go to:
   ```
   http://localhost:5000
   ```

The models will be automatically trained on first run using sample data.

## API Endpoints

### POST /api/detect
Detect if an email is spam.

Request:
```json
{
    "email_text": "Your email content here",
    "algorithm": "both"  // or "negative_selection" or "clonal_selection"
}
```

Response:
```json
{
    "negative_selection": {
        "is_spam": false,
        "confidence": 25.5,
        "details": {...}
    },
    "clonal_selection": {
        "is_spam": false,
        "confidence": 30.0,
        "details": {...}
    },
    "combined": {
        "is_spam": false,
        "confidence": 27.75,
        "verdict": "LEGITIMATE"
    }
}
```

### POST /api/retrain
Retrain models with additional samples.

### GET /api/info
Get information about the algorithms.

### GET /api/health
Health check endpoint.

## How It Works

1. **Feature Extraction**: When an email is submitted, 20 numerical features are extracted from the text.

2. **Negative Selection Detection**:
   - Detectors (that don't match legitimate email patterns) check if the email's features match any of them
   - High match rate = spam

3. **Clonal Selection Detection**:
   - Trained antibodies vote on whether the email is spam or legitimate
   - Majority vote determines classification

4. **Combined Verdict**: Both algorithms' results are combined for the final decision.

## Customization

### Adjusting Detection Sensitivity
In `backend/app.py`, modify these parameters:

```python
NegativeSelectionDetector(
    num_detectors=100,        # More detectors = more thorough
    detection_threshold=0.35  # Lower = more sensitive to spam
)

ClonalSelectionDetector(
    population_size=50,       # Antibody population
    clone_factor=5            # Clones per generation
)
```

### Adding Training Data
Add more email samples to `SAMPLE_LEGITIMATE_EMAILS` and `SAMPLE_SPAM_EMAILS` lists in `backend/app.py`, then delete the `models/` folder and restart the server.

## Technologies Used

- **Backend**: Python, Flask, NumPy
- **Frontend**: HTML5, CSS3, JavaScript (Vanilla)
- **Algorithms**: Negative Selection, Clonal Selection (AIS)
