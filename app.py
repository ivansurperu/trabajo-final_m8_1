from flask import Flask,request, render_template
import joblib
import numpy as np
import sklearn

model = joblib.load('./model/insurance-ml.pkl')
sc_x = joblib.load('./model/scaler_x.pkl')
sc_y = joblib.load('./model/scaler_y.pkl')

app = Flask(__name__)

@app.route('/',methods=['GET','POST'])
def index():
    result=0
    if request.method =='POST':
        edad = int(request.form['edad-display'])
        edad_sc = sc_x.transform(np.array([[edad]]))
        prediction = model.predict(edad_sc)
        prediction_sc = sc_y.inverse_transform(prediction)
        result = round(prediction_sc[0][0],2)

    return render_template('index.html',result=result,edad=edad)

app.run(debug=True)