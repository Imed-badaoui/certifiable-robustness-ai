# Certifiable Robustness of Deep Neural Networks

## Overview
Research on methods to certify neural network reliability against adversarial perturbations, with applications to safety-critical AI systems (autonomous vehicles, healthcare, aerospace).

## Methods Implemented
- **Randomized Smoothing**: Probabilistic certification via Gaussian noise injection
- **Interval Bound Propagation (IBP)**: Deterministic bounds on output perturbations
- **Statistical Validation**: Automated testing pipelines for robustness evaluation

## Implementation
- PyTorch-based evaluation scripts for vision and language models
- Automated adversarial testing with configurable $l_p$ norm constraints
- Reproducible experimentation framework with clear documentation

## Relevance to Industry
Certifiable robustness is critical for deploying AI in safety-critical contexts:
- Autonomous driving perception systems
- Medical diagnostic AI
- Aerospace and defense applications

## Getting Started
```bash
# Clone the repository
git clone https://github.com/Imed-badaoui/certifiable-robustness-ai.git
cd certifiable-robustness-ai

# Install dependencies
pip install -r requirements.txt

# Run a robustness evaluation example
python randomized_smoothing.py --model resnet18 --method randomized_smoothing
