from flask import Blueprint, render_template, request
import pickle
import pandas as pd
import numpy as np

cropRecomm_bp = Blueprint('cropRecomm_bp',__name__)

modelRecomm = pickle.load(open('models/crop_recom_model.pkl','rb'))
Recomencoder = pickle.load(open('models/cropRecom_encoder.pkl','rb'))
modelRecom_cols = pickle.load(open('models/cropRecom_columns.pkl','rb'))
scalerRecomm = pickle.load(open('models/scaler.pkl','rb'))

@cropRecomm_bp.route('/predict', methods=['GET', 'POST']) 
def predict():
    if request.method == 'GET':
        return render_template('crop_recommendation.html')

    try:
        nitrogen = int(request.form.get('nitrogen'))
        phosphorus = int(request.form.get('phosphorus'))
        potassium = int(request.form.get('potassium'))
        ph = float(request.form.get('ph'))
        rainfall = float(request.form.get('rainfall'))
        temperature = float(request.form.get('temperature'))

        encoded_data = pd.DataFrame({
            'N' : [nitrogen],
            'P' : [phosphorus],
            'K' : [potassium],
            'pH' : [ph],
            'rainfall' : [rainfall],
            'temperature' : [temperature]
        })
        

        final_input = encoded_data[modelRecom_cols]
        scaled_features = scalerRecomm.transform(final_input)
        prediction = modelRecomm.predict(scaled_features)[0]

        final_recommendation = Recomencoder.inverse_transform([prediction])

        return render_template('crop_recommendation.html', 
                            prediction_text=f"Recommeded Crop : {final_recommendation}")

    except Exception as e:
        return render_template('crop_recommendation.html', 
                            prediction_text=f"Recommeded Crop : {final_recommendation}")