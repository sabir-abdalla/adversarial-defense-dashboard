# Project: Adversarial Defense Dashboard (AI Security)

## 🎯 Project Overview
Build a full-stack web application that demonstrates how easily Machine Learning models can be fooled (Adversarial Attacks) and how to defend against them (Adversarial Training). 
The user will upload an image, see the model misclassify it due to injected noise, and then see the model succeed after the defense is applied.

## 🤖 AI Agent Roles & Responsibilities

**Lead Agent (Orchestrator):**
- **Goal:** Oversee the entire architecture, ensure API contracts are met, and coordinate the sub-agents. 
- **Tasks:** Set up the monorepo structure, ensure Docker compose works correctly, and manage the integration between the React frontend and FastAPI backend.

**Sub-Agent 1 (ML Engineer):**
- **Goal:** Handle the machine learning model, attacks, and defenses.
- **Tasks:** Train the base model. Implement FGSM (Fast Gradient Sign Method) for attacks. Implement adversarial training for defense. Export the models to a format usable by the backend.

**Sub-Agent 2 (Backend Engineer):**
- **Goal:** Build the FastAPI server.
- **Tasks:** Create endpoints to accept images, run the ML models, and return base64 encoded images + prediction confidence scores.

**Sub-Agent 3 (Frontend Engineer):**
- **Goal:** Build the React dashboard.
- **Tasks:** Create a clean UI for image upload, display the original image, the attacked image, and the prediction results. Implement loading states.

## 📂 Project Structure

```text
adversarial-defense/
├── docker-compose.yml
├── README.md
├── backend/
│   ├── requirements.txt
│   ├── Dockerfile
│   ├── main.py               # FastAPI entry point
│   ├── api/
│   │   └── routes.py         # API endpoints
│   ├── core/
│   │   ├── config.py         # Settings
│   │   └── model_loader.py   # Loads TF models into memory
│   └── ml/
│       ├── train_base.py     # Script to train base model
│       ├── attack.py         # FGSM attack logic
│       ├── defense.py        # Adversarial training logic
│       └── saved_models/     # .keras or .h5 files
└── frontend/
    ├── package.json
    ├── Dockerfile
    ├── src/
    │   ├── App.jsx
    │   ├── index.css
    │   ├── components/
    │   │   ├── ImageUploader.jsx
    │   │   ├── ImageComparison.jsx
    │   │   └── ResultCard.jsx
    │   └── services/
    │       └── api.js        # Axios calls to backend

🛠️ Technical Requirements & Contracts
1. Machine Learning (TensorFlow/Keras)
Dataset: MNIST (handwritten digits) for speed and simplicity.

Base Model: A simple CNN (2 Conv2D layers, MaxPooling, Dense layers) achieving >98% accuracy.

Attack (FGSM): Use tf.GradientTape to calculate the gradient of the loss with respect to the input image, and add a small epsilon (e.g., 0.1) to the image.

Defense: Fine-tune the base model by training it on a mix of clean images and FGSM-attacked images.

2. Backend (FastAPI)
Endpoint 1: POST /api/predict/clean

Input: file (image)

Process: Run image through base model.

Output: {"prediction": int, "confidence": float}

Endpoint 2: POST /api/predict/attack

Input: file (image), epsilon (float, default 0.1)

Process: Generate adversarial noise, add to image, run through base model.

Output: {"original_base64": str, "attacked_base64": str, "prediction": int, "confidence": float}

Endpoint 3: POST /api/predict/defended

Input: file (image)

Process: Run the attacked image through the defended model.

Output: {"prediction": int, "confidence": float}

3. Frontend (React + Tailwind CSS)
UI Layout:

Left panel: Upload image.

Middle panel: Display original image vs. Attacked image (show the noise visually if possible, or just the result).

Right panel: Show the prediction confidence of the Base Model vs. Defended Model.

State Management: Use React useState for image files and API results.

🚀 Execution Plan for the Lead Agent
Initialize the monorepo and docker-compose.yml.

Instruct the ML Agent to train the models and save them to backend/ml/saved_models/.

Instruct the Backend Agent to build the FastAPI app, ensuring it loads the models on startup to avoid latency.

Instruct the Frontend Agent to scaffold the React app and build the UI components.

Run docker-compose up --build and test the full flow.