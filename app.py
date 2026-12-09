from pathlib import Path
import math
import joblib
import pandas as pd
from flask import Flask, jsonify, request, render_template
app=Flask(__name__)
ROOT=Path(__file__).resolve().parent
LIMITS={'cgpa':(4,10),'attendance':(40,100),'backlogs':(0,5),'internships':(0,3),'coding_score':(0,100)}
@app.get('/')
def home(): return render_template('index.html')
@app.post('/predict')
def predict():
    data=request.get_json(silent=True)
    if not isinstance(data,dict): return jsonify(error='Send a JSON object'),400
    values={}
    for key,(lo,hi) in LIMITS.items():
        v=data.get(key)
        if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or not lo<=v<=hi:
            return jsonify(error=f'{key} must be a number between {lo} and {hi}'),400
        if key in ('backlogs','internships') and int(v)!=v: return jsonify(error=f'{key} must be an integer'),400
        values[key]=v
    try:
        model=joblib.load(ROOT/'models/placement.joblib')
        p=float(model.predict_proba(pd.DataFrame([values]))[0,1])
    except Exception:
        app.logger.exception('Prediction failed')
        return jsonify(error='Model unavailable; run train_model.py first'),503
    return jsonify(placement_probability=p,prediction='Placed' if p>=.5 else 'Not placed',notice='Synthetic-data demonstration only')
if __name__=='__main__': app.run(port=5000)
