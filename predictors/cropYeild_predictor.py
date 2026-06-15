from flask import Blueprint, render_template, request
import pickle
import pandas as pd


cropYeild_bp = Blueprint('cropYeild_bp',__name__)
modelYeild = pickle.load(open('models/crop_yeild_model.pkl','rb'))
encoderYield = pickle.load(open('models/cropYeild1_encoder.pkl', 'rb'))
modelYeild_cols = pickle.load(open('models/cropYeild_columns.pkl','rb'))

state_list =['andhra pradesh', 'arunachal pradesh', 'assam', 'bihar', 'goa',
       'gujarat', 'haryana', 'jammu and kashmir', 'karnataka', 'kerala',
       'madhya pradesh', 'maharashtra', 'manipur', 'meghalaya', 'mizoram',
       'nagaland', 'odisha', 'punjab', 'rajasthan', 'tamil nadu',
       'telangana', 'uttar pradesh', 'west bengal', 'chandigarh',
       'dadra and nagar haveli', 'himachal pradesh', 'puducherry',
       'sikkim', 'tripura', 'andaman and nicobar islands', 'chhattisgarh',
       'uttarakhand', 'jharkhand']

crop_list = ['cotton', 'jowar', 'maize', 'moong', 'ragi', 'rice', 'sunflower',
       'wheat', 'sesamum', 'soyabean', 'jute', 'onion', 'potato',
       'sweetpotato', 'turmeric', 'barley', 'banana', 'coriander',
       'garlic', 'blackpepper', 'cardamom', 'cashewnuts', 'coffee',
       'ladyfinger', 'brinjal', 'cucumber', 'grapes', 'mango', 'orange',
       'tomato', 'pomegranate', 'ginger']

@cropYeild_bp.route('/predict', methods=['GET', 'POST']) 
def predict():

    sorted_states = sorted(state_list)
    sorted_crops = sorted(crop_list)

    if request.method == 'GET':
        return render_template('crop_yeild.html', states=sorted_states,crops=sorted_crops)

    try:
        n =int(request.form.get('n'))
        p = int(request.form.get('p'))
        k = int(request.form.get('k'))
        ph = float(request.form.get('ph'))
    
        temp = float(request.form.get('temp'))
        rainfall = float(request.form.get('rainfall'))
        area = float(request.form.get('area'))
        production_prev = float(request.form.get('prod'))

        crop_type = request.form.get('cropType')
        state = request.form.get('state')

        
        input_df = pd.DataFrame({
            'Crop': [crop_type],
            'State_Name': [state],
            'Season': ['Kharif']
            })

        
        encoded_df = encoderYield.transform(input_df[['Crop', 'State_Name']])

        encoded_data = pd.DataFrame({
            'N' : [n],
            'P' : [p],
            'K' : [k],
            'pH' : [ph],
            'rainfall' : [rainfall],
            'temperature' : [temp],
            'Area_in_hectares' : [area],
            'state_Encoded' : [encoded_df.iloc[0,1]],
            'Production_in_tons' : [production_prev],
            'Crop_encoded' : [encoded_df.iloc[0,0]]
        })
        

        final_input = encoded_data[modelYeild_cols]
        prediction = modelYeild.predict(final_input)[0]

        return render_template('crop_yeild.html', 
                               states=sorted_states, 
                               crops=sorted_crops,
                               prediction_text=f"Predicted Yeild : {round(prediction, 2)}")
    
    except Exception as e:
        return render_template('crop_yeild.html', 
                               states=sorted_states, 
                               crops=sorted_crops,
                               prediction_text=f"Prediction Error: {str(e)}")