from flask import Flask, render_template
from predictors.cropPrice_predictor import cropPrice_bp, State_list, Commodity_list
from predictors.cropYeild_predictor import cropYeild_bp, state_list, crop_list
from predictors.cropRecomm_predictor import cropRecomm_bp
from predictors.cropFertilizer_predictor import cropFertilizer_bp, cropsUsed_list, Soil_list

app = Flask(__name__)

@app.route('/')
def home():
    return render_template("index1.html")

app.register_blueprint(cropPrice_bp, url_prefix='/price')
app.register_blueprint(cropYeild_bp, url_prefix='/yeild')
app.register_blueprint(cropRecomm_bp, url_prefix='/Recomm')
app.register_blueprint(cropFertilizer_bp, url_prefix='/Fertilizer')

@app.route('/crop-recommendation')
def crop_recommendation():
    return render_template("crop_recommendation.html")

@app.route('/crop-yeild')
def crop_yeild():
    return render_template("crop_yeild.html",states=sorted(state_list),crops=sorted(crop_list))

@app.route('/fertilizer')
def crop_fertilizer():
    return render_template("crop_fertilizer.html",CropsUsed=sorted(cropsUsed_list), Soil=sorted(Soil_list))

@app.route('/crop-price')
def crop_price():
    return render_template("crop_price.html",states=sorted(State_list),commodities=sorted(Commodity_list))

if __name__ == "__main__":
    app.run(debug=True)