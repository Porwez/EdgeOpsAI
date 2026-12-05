# EdgeOps AI — AI-Powered Predictive Maintenance System

An end-to-end AI-powered predictive maintenance platform that combines **Machine Learning, Explainable AI, Real-Time IoT Streaming, and Generative AI** to monitor industrial machines, predict potential failures, explain model predictions, and provide maintenance recommendations.

EdgeOps AI uses **XGBoost** for machine failure prediction, **SHAP** for explainability, **Apache Kafka** for real-time sensor streaming, and a **Google Gemini-powered AI assistant** built using LangGraph and Retrieval-Augmented Generation (RAG).

The platform includes an interactive Streamlit dashboard, a FastAPI backend, and SQLite-based historical monitoring.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Dashboard Screenshots](#dashboard-screenshots)
- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Machine Learning](#machine-learning)
- [Explainable AI with SHAP](#explainable-ai-with-shap)
- [Real-Time IoT Simulation and Kafka](#real-time-iot-simulation-and-kafka)
- [Live Monitoring and Risk Intelligence](#live-monitoring-and-risk-intelligence)
- [Generative AI Maintenance Assistant](#generative-ai-maintenance-assistant)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Running the Application](#running-the-application)
- [API Documentation](#api-documentation)
- [Testing](#testing)
- [Future Improvements](#future-improvements)
- [Disclaimer](#disclaimer)
- [Author](#author)

---

## Project Overview

Industrial equipment failures can lead to unexpected downtime, maintenance costs, and production disruptions. Traditional maintenance approaches often rely on scheduled inspections or reactive repairs after equipment failure.

EdgeOps AI explores a predictive approach by monitoring machine sensor readings and using machine learning to estimate equipment failure probability.

The system goes beyond conventional prediction by integrating:

- Explainable predictions using SHAP.
- Real-time sensor data streaming using Apache Kafka.
- Historical machine health and risk tracking using SQLite.
- An AI maintenance assistant powered by Google Gemini.
- Retrieval of relevant maintenance knowledge from technical PDF manuals.

The objective is to transform industrial sensor data into interpretable machine-health insights.

## Dashboard Screenshots

The following screenshots are captured from the EdgeOps AI Streamlit dashboard.

### System Overview

![EdgeOps AI Overview](screenshots/overview.png)

### Machine Learning Analytics

#### Model Comparison

![Model Comparison](screenshots/model-comparison.png)

#### Failure Analysis

![Failure Analysis](screenshots/failure-analysis.png)

#### Feature Importance

![Feature Importance](screenshots/feature-importance.png)

#### Prediction Explorer

![Prediction Explorer](screenshots/prediction-explorer.png)

### Explainable AI — SHAP

#### Global SHAP Feature Importance

![SHAP Global Analysis](screenshots/shap-global-analysis.png)

#### Individual Prediction Explanation

![SHAP Prediction Explainer](screenshots/shap-prediction.png)

### Real-Time Industrial Monitoring

#### Live Machine Monitoring

![Live Machine Monitoring](screenshots/live-machine-monitoring.png)

#### Historical Risk Intelligence

![Historical Risk Intelligence](screenshots/historical-risk-intelligence.png)

### Generative AI Maintenance Assistant

![AI Maintenance Assistant](screenshots/ai-maintenance-assistant.png)

### Additional Dashboard Details

<details>
<summary>Failure precision-recall trade-off</summary>

![Failure precision and recall](screenshots/failure-precision-recall-detail.png)
</details>

<details>
<summary>Feature importance detail</summary>

![Feature importance detail](screenshots/feature-importance.png)
</details>

<details>
<summary>SHAP contribution breakdown</summary>

![SHAP contributions](screenshots/shap-contributions-detail.png)
</details>

<details>
<summary>AI assistant response and supporting documentation</summary>

![AI assistant response detail](screenshots/ai-assistant-response-detail.png)
</details>

<details>
<summary>Historical alert log</summary>

![Historical alerts](screenshots/historical-alerts-detail.png)
</details>

<details>
<summary>Live monitoring sensor trends</summary>

![Live monitoring trends](screenshots/live-monitoring-trends-detail.png)
</details>

---

## Key Features

### Predictive Maintenance
- XGBoost-based machine failure prediction.
- Failure probability estimation.
- Validation-based classification threshold selection.
- Comparison of multiple machine learning algorithms.

### Explainable AI
- Global feature importance using SHAP.
- Individual prediction explanations.
- Positive and negative feature contributions.
- SHAP additivity verification.

### Real-Time IoT Streaming
- Simulated industrial machine sensor readings.
- Apache Kafka-based event streaming.
- Independent Kafka consumer groups.
- Continuous machine-health prediction.

### Live Machine Monitoring
- Sensor reading monitoring.
- Failure probability tracking.
- Operational risk classification.
- Machine-specific health reports.
- Risk transition and alert history.

### Generative AI Maintenance Assistant
- Google Gemini integration.
- LangGraph-based AI agent.
- Machine-specific conversational analysis.
- SHAP-based prediction explanations.
- Maintenance manual retrieval using RAG.
- Session-based conversational context.

### Backend and Dashboard
- FastAPI REST API.
- Interactive Streamlit dashboard.
- SQLite monitoring database.
- Docker-based application environment.

---

## System Architecture

```mermaid
flowchart TD
    A[Industrial IoT Simulator] --> B[Kafka Producer]
    B --> C[Apache Kafka]
    C --> D[Prediction Consumer]
    C --> E[Dashboard Consumer]

    D --> F[XGBoost Prediction]
    F --> G[Machine Health Reports]

    E --> H[XGBoost Prediction]
    H --> I[Risk Classification]
    I --> J[SHAP Explainability]
    J --> K[SQLite Live Database]

    K --> L[FastAPI Backend]
    L --> M[Streamlit Dashboard]

    N[User Question] --> O[LangGraph AI Agent]
    O --> P[Google Gemini]
    O --> Q[Machine Health Tools]
    O --> R[ChromaDB RAG]
    R --> S[Maintenance PDF Manuals]

    Q --> K
    P --> T[AI Maintenance Response]
    R --> T
    T --> L
```

The architecture separates sensor simulation, event streaming, model inference, monitoring, and conversational AI into distinct components.

## Machine Learning

### Dataset

The project uses the **AI4I 2020 Predictive Maintenance Dataset**.

| Property | Details |
|---|---|
| Dataset | AI4I 2020 Predictive Maintenance |
| Total records | 10,000 |
| Original columns | 14 |
| Machine failure cases | 339 |
| Normal cases | 9,661 |
| Failure rate | 3.39% |
| Target variable | Machine failure |
| Selected input features | 6 |

### Feature Engineering

The model uses six input features:

| Feature | Description |
|---|---|
| Air temperature [K] | Operating air temperature |
| Process temperature [K] | Machine process temperature |
| Rotational speed [rpm] | Machine rotational speed |
| Torque [Nm] | Applied machine torque |
| Tool wear [min] | Accumulated tool wear |
| Type | Machine category (L, M, H) |

Identifier columns such as UDI and Product ID are excluded. Failure-component indicators such as TWF, HDF, PWF, OSF, and RNF are also excluded to avoid target leakage.

### Preprocessing Pipeline

**Numerical features**
- Missing-value handling using median imputation.

**Categorical features**
- Missing-value handling using most-frequent imputation.
- One-hot encoding with unknown-category handling.

The dataset is divided into stratified training, validation, and test sets:

| Dataset | Records |
|---|---:|
| Training | 6,400 |
| Validation | 1,600 |
| Testing | 2,000 |

### Model Performance

Three machine learning algorithms were evaluated: XGBoost, Random Forest, and Logistic Regression.

The following results were obtained on the held-out test dataset:

| Metric | XGBoost | Random Forest | Logistic Regression |
|---|---:|---:|---:|
| Accuracy | 97.95% | 97.55% | 94.70% |
| Precision | 67.09% | 66.67% | 32.73% |
| Recall | 77.94% | 55.88% | 52.94% |
| F1-Score | 72.11% | 60.80% | 40.45% |
| PR-AUC | 0.8051 | 0.7181 | 0.3914 |

**XGBoost was selected as the primary prediction model** because it achieved the strongest overall performance among the evaluated models.

### Classification Threshold

Machine failures are relatively rare in the dataset, making class imbalance an important consideration.

Instead of relying only on the default 0.5 threshold, the project selects a classification threshold using validation data to maximize the F1-score.

The selected XGBoost threshold was approximately `0.52817`.

## Explainable AI with SHAP

EdgeOps AI integrates **SHAP (SHapley Additive exPlanations)** to make machine learning predictions interpretable.

### Global Feature Importance

The following features were among the most influential in the trained XGBoost model:

| Feature | Mean Absolute SHAP Importance |
|---|---:|
| Torque | 0.0263 |
| Tool wear | 0.0237 |
| Air temperature | 0.0235 |
| Rotational speed | 0.0215 |
| Process temperature | 0.0096 |
| Type_L | 0.0008 |
| Type_H | 0.0006 |
| Type_M | 0.0006 |

These values are from the dashboard's global SHAP analysis using 200 observations.

### Individual Prediction Explanations

SHAP explanations include:
- Feature-level contributions.
- Positive contributions that increase the model output.
- Negative contributions that decrease the model output.
- Base prediction value.
- Reconstructed prediction probability.
- Additivity difference.

SHAP explains model behaviour and does not establish physical causation between sensor measurements and machine failures.

---

## Real-Time IoT Simulation and Kafka

EdgeOps AI implements a software-based industrial IoT simulation pipeline using **Apache Kafka 4.1.1**.

### IoT Sensor Simulation

The `src/iot/simulator.py` module simulates three industrial machines:

| Machine ID | Machine Type |
|---|---|
| MACHINE_001 | M |
| MACHINE_002 | L |
| MACHINE_003 | H |

Each machine generates:
- Air temperature (K).
- Process temperature (K).
- Rotational speed (RPM).
- Torque (Nm).
- Tool wear (min).

The simulator introduces sensor variations and occasional abnormal operating conditions. It generates one reading for each machine per cycle, followed by a two-second delay.

### Kafka Producer

The `src/kafka/producer.py` module:
1. Generates readings using the IoT simulator.
2. Serializes sensor events into JSON.
3. Uses machine IDs as Kafka message keys.
4. Publishes events to the `machine-sensor-data` topic.
5. Logs message partitions and offsets.
6. Handles producer errors and graceful shutdown.

### Dual Kafka Consumer Architecture

The project uses two independent Kafka consumers with separate consumer groups.

#### 1. Prediction Consumer

File: `src/kafka/consumer.py`

- Consumes incoming sensor events.
- Validates required sensor fields.
- Runs the XGBoost prediction pipeline.
- Calculates machine failure probabilities.
- Applies the model classification threshold.
- Logs structured machine health reports.
- Tracks processed and failed events.

Consumer group: `edgeops-prediction-consumer`

#### 2. Dashboard Consumer

File: `src/kafka/dashboard_consumer.py`

This consumer powers live monitoring and historical risk intelligence.

Its processing workflow:
1. Consumes incoming sensor events.
2. Validates required sensor measurements.
3. Generates XGBoost predictions.
4. Classifies operational risk.
5. Runs SHAP explanations when predicted failure probability reaches the operational risk threshold.
6. Stores readings, predictions, risk levels, and available SHAP explanations in SQLite.
7. Records risk transitions and generates operational risk alerts.

Consumer group: `edgeops-dashboard-consumer`

### Operational Risk Classification

The dashboard consumer uses an independent operational risk threshold of 20%.

| Condition | Risk Classification |
|---|---|
| Failure probability >= model threshold | HIGH |
| Failure probability >= 20% and below model threshold | ELEVATED |
| Failure probability below 20% | LOW |

The operational risk threshold is separate from the XGBoost classification threshold. SHAP explanations are generated when predicted failure probability reaches 20% or higher.

### Kafka Configuration

| Configuration | Value |
|---|---|
| Kafka image | `apache/kafka:4.1.1` |
| Deployment mode | KRaft |
| Topic | `machine-sensor-data` |
| Number of partitions | 3 |
| Prediction consumer group | `edgeops-prediction-consumer` |
| Dashboard consumer group | `edgeops-dashboard-consumer` |
| Internal listener | `kafka:9092` |
| External listener | `localhost:9094` |
| Persistent storage | `kafka_data` |

Kafka runs in KRaft mode, without a separate ZooKeeper service.

## Live Monitoring and Risk Intelligence

EdgeOps AI uses SQLite to maintain historical machine monitoring information.

The `src/live_store.py` module manages the monitoring database.

### Machine Readings

The database stores:
- Machine ID and machine type.
- Sensor measurements.
- Event timestamps.
- Failure probabilities.
- Model decision thresholds.
- Predicted machine status.
- Operational risk levels.
- SHAP feature contributions.
- SHAP base and reconstructed prediction values.

### Risk Event Tracking

The system records risk transitions, including:
- `INITIAL_STATUS`
- `HIGH_RISK_ALERT`
- `ELEVATED_RISK_ALERT`
- `RISK_RECOVERY`
- `RISK_TRANSITION`

Risk events are recorded when a machine changes its risk classification.

### Dashboard Capabilities

The Streamlit dashboard provides:
- Live machine health monitoring.
- Current failure probabilities.
- Operational risk classification.
- Historical machine readings.
- Risk transition history.
- Alert history.
- Machine-specific monitoring information.

## Generative AI Maintenance Assistant

EdgeOps AI integrates **Google Gemini, LangChain, and LangGraph** to create a conversational maintenance assistant.

The assistant can answer questions about machine health, explain predictions, retrieve maintenance knowledge, and provide context-aware recommendations.

### AI Agent Tools

| Tool | Function |
|---|---|
| `predict_machine_failure` | Predicts machine failure from sensor readings |
| `explain_machine_prediction` | Generates SHAP-based explanations |
| `search_maintenance_manuals` | Retrieves relevant maintenance documentation |
| `get_machine_health` | Retrieves the latest machine health information |

### Machine-Aware Intelligence

The assistant can retrieve the latest information for a particular machine.

Example questions:
- Why is MACHINE_003 at high risk?
- Which sensor contributes most to its predicted failure probability?
- Explain the SHAP contributions for this machine.
- What preventive maintenance actions should be prioritised?
- What do the maintenance manuals recommend?

The assistant uses actual machine readings and model predictions when answering machine-specific questions.

### Retrieval-Augmented Generation (RAG)

The project implements a document retrieval pipeline using ChromaDB.

1. Loads maintenance manuals in PDF format.
2. Extracts text from the documents.
3. Splits the extracted text into smaller chunks.
4. Generates embeddings using ChromaDB's embedding functionality.
5. Stores document chunks in a ChromaDB vector store.
6. Retrieves relevant passages based on user questions.
7. Provides retrieved context to the Gemini-powered AI agent.

### Knowledge Base

The development environment used technical maintenance documentation, including OSHA safety documentation and the SKF Bearing Maintenance Handbook.

The PDF manuals and generated vector database are not included in the GitHub repository. Users must provide manuals they are authorised to use and generate their own local vector store.

### Conversational Memory

The dashboard maintains machine-specific conversation history using Streamlit session state. This allows follow-up questions to use previous messages during the active dashboard session.

Conversation history is session-based and is not persistent across new sessions or server restarts.

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python 3.12 |
| Machine Learning | Scikit-learn, XGBoost |
| Explainable AI | SHAP |
| Data Processing | Pandas, NumPy |
| Generative AI | Google Gemini |
| AI Agent Framework | LangChain, LangGraph |
| RAG and Vector Database | ChromaDB, PyPDF |
| Streaming | Apache Kafka |
| Backend | FastAPI, Uvicorn |
| Frontend | Streamlit |
| Database | SQLite |
| Visualization | Plotly |
| Containerization | Docker, Docker Compose |
| Testing | Pytest |

## Project Structure

```text
EdgeOpsAI/
│
├── data/
│   ├── raw/                       # Original dataset
│   ├── knowledge_base/            # Local maintenance PDF manuals
│   ├── vector_store/              # Generated ChromaDB storage
│   ├── live/                      # SQLite monitoring database
│   └── onnx_cache/                # Embedding model cache
│
├── models/
│   ├── xgboost.joblib
│   ├── random_forest.joblib
│   └── logistic_regression.joblib
│
├── screenshots/                  # Dashboard screenshots
│
├── src/
│   ├── api/
│   │   ├── __init__.py
│   │   ├── client.py
│   │   └── main.py
│   ├── iot/
│   │   ├── __init__.py
│   │   └── simulator.py
│   ├── kafka/
│   │   ├── __init__.py
│   │   ├── producer.py
│   │   ├── consumer.py
│   │   └── dashboard_consumer.py
│   ├── llm/
│   │   ├── __init__.py
│   │   ├── agent.py
│   │   ├── gemini_client.py
│   │   └── tools.py
│   ├── rag/
│   │   ├── __init__.py
│   │   ├── ingest.py
│   │   └── retriever.py
│   ├── dashboard.py
│   ├── predict.py
│   ├── explainer.py
│   └── live_store.py
│
├── tests/
│   ├── test_predict.py
│   └── test_explainer.py
│
├── .env
├── .gitignore
├── Dockerfile
├── compose.yaml
├── requirements.txt
└── README.md
```

---

## Getting Started

### Prerequisites

- Python 3.12
- Docker Desktop
- Git
- Google Gemini API key

### 1. Clone the Repository

```bash
git clone https://github.com/Porwez/EdgeOpsAI.git
cd EdgeOpsAI
```

### 2. Configure Environment Variables

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_gemini_api_key
```

Keep your API key private. Never commit the `.env` file or expose your credentials publicly.

### 3. Install Dependencies

Create a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### 4. Prepare the Dataset

Place the AI4I 2020 dataset in:

```text
data/raw/ai4i2020.csv
```

The trained model artifacts should be available in:

```text
models/
```

The prediction pipeline uses these saved model artifacts. If they are not present in your checkout, train the models using the project's training script before running predictions.

### 5. Prepare the Maintenance Knowledge Base

Place authorised maintenance PDF manuals inside:

```text
data/knowledge_base/
```

Run the document ingestion pipeline:

```bash
python -m src.rag.ingest
```

This extracts document content, creates chunks, and indexes them in the local ChromaDB vector store.

The vector database is generated locally and is not included in the repository.

### 6. Build the Docker Image

```bash
docker build -t edgeops-ai .
```

The Dockerfile uses Python 3.12 slim, installs dependencies from `requirements.txt`, and copies the application into `/app`.

### 7. Start Apache Kafka

```bash
docker compose -f compose.yaml up -d kafka
```

Check the service:

```bash
docker compose -f compose.yaml ps
```

Kafka exposes two listeners:

| Execution environment | Bootstrap server |
|---|---|
| Windows host | `localhost:9094` |
| Docker Compose network | `kafka:9092` |

---

## Running the Application

The application components can be started independently.

### 1. Start the FastAPI Backend

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

API: http://localhost:8000

Interactive API documentation: http://localhost:8000/docs

### 2. Start the Streamlit Dashboard

```bash
streamlit run src/dashboard.py
```

Dashboard: http://localhost:8501

The dashboard connects to the FastAPI backend. For local execution, its API URL should point to `http://localhost:8000`.

### 3. Start the Kafka Producer

From PowerShell:

```powershell
$env:KAFKA_BOOTSTRAP_SERVERS="localhost:9094"
python -m src.kafka.producer
```

The producer automatically invokes the IoT sensor simulator. It continuously generates readings for all three simulated machines and publishes them to Kafka. There is no need to run `src/iot/simulator.py` separately.

### 4. Start the Dashboard Consumer

The dashboard consumer is configured to connect to `kafka:9092`, so it must run inside the Docker network.

Using the development Docker network and image:

```powershell
docker run --rm --network edgeopsai_default --mount "type=bind,source=$($PWD.Path),target=/app" -w /app -e PYTHONPATH=/app edgeops-ai python -u src/kafka/dashboard_consumer.py
```

This consumer initializes the SQLite monitoring database, processes incoming sensor readings, runs predictions, classifies operational risk, generates SHAP explanations when required, and stores monitoring information.

### 5. Optionally Start the Prediction Consumer

```powershell
docker run --rm --network edgeopsai_default --mount "type=bind,source=$($PWD.Path),target=/app" -w /app -e PYTHONPATH=/app edgeops-ai python -u src/kafka/consumer.py
```

This consumer independently processes Kafka messages and logs machine health reports.

### Docker Networking Note

The Docker network name `edgeopsai_default` is based on the development environment's Compose project name. When running under a different Compose project name, inspect the available networks using:

```powershell
docker network ls
```

Use the actual network name associated with the Kafka service.

The Kafka consumers use the internal Docker listener, while the Windows-hosted producer uses the external listener.

---

## API Documentation

The FastAPI backend exposes REST endpoints for predictions, explanations, monitoring, and the AI assistant.

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API information |
| GET | `/health` | Health check |
| POST | `/predict` | Predict machine failure |
| POST | `/explain` | Explain a prediction using SHAP |
| GET | `/machines` | Retrieve monitored machines |
| GET | `/readings` | Retrieve recent machine readings |
| GET | `/alerts` | Retrieve alert history |
| GET | `/risk-history` | Retrieve historical risk transitions |
| POST | `/ask` | Ask the AI maintenance assistant |
| POST | `/machines/{machine_id}/ask` | Ask machine-specific questions |

Interactive API documentation is available at:

http://localhost:8000/docs

## Dashboard Pages

The Streamlit application contains ten main sections:

| Page | Functionality |
|---|---|
| Overview | Project and machine health overview |
| Model Comparison | Compare trained ML models |
| Failure Analysis | Analyze failure patterns |
| Feature Importance | Visualize model feature importance |
| Prediction Explorer | Explore machine failure predictions |
| SHAP Global Analysis | Understand global feature contributions |
| SHAP Prediction Explainer | Explain individual predictions |
| Live Machine Monitoring | Monitor real-time machine readings |
| Historical Risk Intelligence | Analyze historical risk events |
| AI Maintenance Assistant | Ask machine-specific maintenance questions |

## Testing

Run the test suite:

```bash
pytest -v
```

The project previously passed **33 automated tests**, covering prediction and SHAP explanation functionality.

---

## Future Improvements

Potential extensions include:

- Integration with physical industrial IoT sensors.
- Automated model retraining using newly collected operational data.
- Advanced anomaly detection for sensor behaviour.
- Persistent conversational memory across dashboard sessions.
- Role-based authentication and access control.
- Automated maintenance scheduling and notifications.
- Model drift monitoring and performance tracking.
- Deployment to cloud infrastructure.

## Disclaimer

EdgeOps AI is an experimental predictive maintenance project developed using a simulated industrial environment and a public benchmark dataset.

Predicted failure probabilities represent model estimates and do not confirm actual physical machine failures.

SHAP explanations describe model behaviour and do not establish physical causation.

Maintenance recommendations are informational and should be evaluated by qualified personnel against actual equipment conditions and site safety procedures.

---

## Author

**Porwez Hussain**

B.Tech — Electronics Engineering (VLSI Design & Technology)  
Manipal Institute of Technology, MAHE

- GitHub: [Porwez](https://github.com/Porwez)
- Project Repository: [EdgeOps AI](https://github.com/Porwez/EdgeOpsAI)

If you find this project interesting, consider giving the repository a star!
