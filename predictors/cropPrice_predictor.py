from flask import Blueprint, render_template, request
import pickle
import pandas as pd
import numpy as np


cropPrice_bp = Blueprint('cropPrice_bp',__name__)

model = pickle.load(open('models/crop_price1_model.pkl','rb'))
encoder = pickle.load(open('models/crop_encoder.pkl','rb'))
encoder1 = pickle.load(open('models/crop_encoder1.pkl','rb'))
model_cols = pickle.load(open('models/crop_columns.pkl','rb'))

State_list =['Gujarat', 'Madhya Pradesh', 'Rajasthan', 'Karnataka', 'Kerala',
       'Punjab', 'Uttar Pradesh', 'Chattisgarh', 'Haryana',
       'Himachal Pradesh', 'Maharashtra', 'NCT of Delhi', 'Odisha',
       'Uttrakhand', 'West Bengal', 'Assam', 'Manipur',
       'Jammu and Kashmir', 'Meghalaya', 'Nagaland', 'Tripura',
       'Telangana', 'Tamil Nadu', 'Andhra Pradesh', 'Pondicherry',
       'Jharkhand', 'Goa', 'Mizoram', 'Andaman and Nicobar']

Commodity_list = ['Apple', 'Banana', 'Bitter+gourd', 'Bottle+gourd', 'Cabbage',
       'Cauliflower', 'Cucumbar(Kheera)', 'Garlic', 'Ginger(Green)',
       'Green+Chilli', 'Gur(Jaggery)', 'Lemon', 'Maize', 'Mustard',
       'Onion', 'Paddy(Dhan)(Common)', 'Pomegranate', 'Potato', 'Pumpkin',
       'Raddish', 'Rice', 'Soyabean', 'Tomato', 'Wheat']

@cropPrice_bp.route('/predict', methods=['GET', 'POST']) 
def predict():

    sorted_states = sorted(State_list)
    sorted_commodity = sorted(Commodity_list)

    if request.method == 'GET':
        return render_template('crop_price.html', states=sorted_states, commodities=sorted_commodity)

    try:

        state = request.form.get('state')
        district = request.form.get('district')
        market = request.form.get('market')
        commodity = request.form.get('commodity')
    
        year = int(request.form.get('year'))
        month = int(request.form.get('month'))
        day = int(request.form.get('day'))
        

        # Creating DataFrame for the Encoder
        input_df = pd.DataFrame({
            'state': [state],
            'district': [district],
            'market': [market],
            'commodity_name': [commodity]
            })

        # 3. Apply Target Encoding
        encoded_df = encoder.transform(input_df[['district','market']])
        encoded_df2 = encoder1.transform(input_df[['commodity_name','state']])

        # 4. Add the Date features
        encoded_data = pd.DataFrame({
    'district_Encoded' : [encoded_df.iloc[0,0]],
    'market_Encoded' : [encoded_df.iloc[0,1]],
    'commodity_name_Encoded' : [encoded_df2.iloc[0,0]],
    'state_Encoded' : [encoded_df2.iloc[0,1]],
    'Year' : [year],
    'Month' : [month],
    'Day_of_Month' : [day],
    'price_lag_1' : [price_lag_1]
})
        

        final_input = encoded_data[model_cols]
        prediction = model.predict(final_input)[0]

        return render_template('crop_price.html', 
                               states=sorted_states, 
                               commodities=sorted_commodity,
                               prediction_text=f"Predicted Rate : {round(prediction, 2)}")
    
    except Exception as e:
        return render_template('crop_price.html', 
                               states=sorted_states, 
                               commodity=sorted_commodity,
                               prediction_text=f"Prediction Error: {str(e)}")