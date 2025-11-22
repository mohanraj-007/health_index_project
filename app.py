from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)
model = joblib.load("tyre_health_model.pkl")

def predict_health_index(data):
    input_array = np.array([data])
    prediction = model.predict(input_array)[0]
    return round(prediction, 2)

@app.route('/', methods=['GET','POST'])
def home():
    prediction = None
    error = None
    if request.method == 'POST':
        try:
            fields = ['TKPH','Pressure','TreadDepth','AgeMonths','RoadCondition','InternalTemp','NumRepairs']
            input_data = [float(request.form[f]) for f in fields]
            prediction = predict_health_index(input_data)
        except ValueError:
            error = "Please enter valid numbers for all fields."
        except Exception as e:
            error = str(e)
    return render_template('index.html', prediction=prediction, error=error)

if __name__ == '__main__':
    app.run(debug=True)
