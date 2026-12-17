#!/bin/bash
cd /Users/annessc/surf-temp-predictor || exit 1
/Users/annessc/surf-temp-predictor/.venv/bin/python /Users/annessc/surf-temp-predictor/scripts/fetch_data.py
/Users/annessc/surf-temp-predictor/.venv/bin/python /Users/annessc/surf-temp-predictor/scripts/predict_now.py | tee /Users/annessc/surf-temp-predictor/latest_nowcast.txt
