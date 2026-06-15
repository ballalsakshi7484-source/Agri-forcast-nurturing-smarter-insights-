from flask import Blueprint, render_template, request
import pickle
import pandas as pd
import numpy as np

cropFertilizer_bp = Blueprint('cropFertilizer_bp',__name__)

modelFertilizer = pickle.load(open('models/crop_fertilizerXGB_model.pkl','rb'))
SoilEncoder = pickle.load(open('models/cropFertilizerSoil_encoder.pkl','rb'))
CropEncoder = pickle.load(open('models/cropFertilizerCrop_encoder.pkl','rb'))
FertilizerEncoder = pickle.load(open('models/cropFertilizerFertilizer_encoder.pkl','rb'))
modelFertilizer_cols = pickle.load(open('models/crop_Fertilizer1_columns.pkl','rb'))
scalerFertilizer = pickle.load(open('models/scalerFertilizer.pkl','rb'))

cropsUsed_list= ['Black Gram', 'Apple', 'Sugarcane', 'Wheat', 'Millet', 'Peas',
       'Grapes', 'Pigeon Peas', 'Watermelon', 'Pomegranate', 'Tobacco',
       'Mung Bean', 'Muskmelon', 'Orange', 'Papaya', 'Ground Nut',
       'Lentil', 'Mango', 'Moth Beans', 'Rice', 'Adzuki Beans',
       'Kidney Beans', 'Maize', 'Cotton', 'Banana', 'Chickpea']

Soil_list = ['Loamy Soil', 'Acidic Soil', 'Peaty Soil', 'Neutral Soil',
       'Alkaline Soil']

@cropFertilizer_bp.route('/predict', methods=['GET', 'POST']) 
def predict():

    sorted_cropsUsed = sorted(cropsUsed_list)
    sorted_soil = sorted(Soil_list)

    if request.method == 'GET':
        return render_template('crop_fertilizer.html', CropsUsed=sorted_cropsUsed, Soil=sorted_soil)

    try:
        temperature = float(request.form.get('temperature'))
        moisture = float(request.form.get('moisture'))
        rainfall = float(request.form.get('rainfall'))
        ph = float(request.form.get('ph'))
        rainfall = float(request.form.get('rainfall'))
        n = float(request.form.get('n'))
        p = float(request.form.get('p'))
        k =  float(request.form.get('k'))
        carbon = float(request.form.get('carbon'))
        soil = request.form.get('soil').strip()
        crop = request.form.get('crop').strip()

        input_df = pd.DataFrame({
            'Soil': [soil],
            'Crop': [crop]
            })

        encoded_df = SoilEncoder.transform(input_df['Soil'])
        encoded_df2 = CropEncoder.transform(input_df['Crop'])

        encoded_data = pd.DataFrame({
            'Temperature' : [temperature],
            'Moisture' : [moisture],
            'Rainfall' : [rainfall],
            'PH' : [ph],
            'Nitrogen' : [n],
            'Phosphorous' : [p],
            'Potassium' : [k],
            'Carbon' : [carbon],
            'Soil_Label' : [encoded_df[0]],
            'Crop_Label' : [encoded_df2[0]]
        })

        final_input = encoded_data[modelFertilizer_cols]
        scaled_features = scalerFertilizer.transform(final_input)
        prediction = modelFertilizer.predict(scaled_features)[0]
        
        
        final_recommendation = FertilizerEncoder.inverse_transform([prediction])
        

        return render_template('crop_fertilizer.html', 
                               CropsUsed=sorted_cropsUsed, 
                               Soil=sorted_soil,
                               prediction_text=f"Recommeded Fertilizer : {final_recommendation}")

    except Exception as e:
        return render_template('crop_fertilizer.html', 
                               CropsUsed=sorted_cropsUsed, 
                               Soil=sorted_soil,
                               prediction_text=f"Prediction Error: {str(e)}")