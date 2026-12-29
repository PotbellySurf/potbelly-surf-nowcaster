#!/bin/bash
cd /Users/annessc/Surf-Nowcaster || exit 1
/Users/annessc/Surf-Nowcaster/.venv/bin/python /Users/annessc/Surf-Nowcaster/scripts/fetch_data.py
/Users/annessc/Surf-Nowcaster/.venv/bin/python /Users/annessc/Surf-Nowcaster/scripts/predict_now.py | tee /Users/annessc/Surf-Nowcaster/latest_nowcast.txt
