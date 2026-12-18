#!/bin/bash
# Reproduce the final Kaggle submission (2023190779_final.csv)
set -e
pip install -q -r requirements.txt
python main.py
