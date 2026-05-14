from flask import Flask, request, jsonify
import pickle
import pandas as pd

application  = Flask(__name__)

# Load model secara global agar hanya dipanggil sekali saat server jalan
try:
    with open('model_harga_mobil.pkl', 'rb') as file:
        model = pickle.load(file)
except FileNotFoundError:
    print("Error: File model_harga_mobil.pkl tidak ditemukan!")
    model = None

@application.route('/predict', methods=['POST'])
def predict_price():
    if model is None:
        return jsonify({'status': 'error', 'message': 'Model tidak siap.'}), 500

    try:
        # Menangkap payload JSON dari request
        data = request.get_json()

        # Menyusun data ke dalam dictionary sesuai fitur saat training
        # Nilai default ditambahkan untuk berjaga-jaga jika ada field yang terlewat
        features = {
            'Engine_size': [data.get('Engine_size', 2.5)],
            'Horsepower': [data.get('Horsepower', 150)],
            'Wheelbase': [data.get('Wheelbase', 100.0)],
            'Width': [data.get('Width', 70.0)],
            'Length': [data.get('Length', 180.0)],
            'Curb_weight': [data.get('Curb_weight', 3.0)],
            'Fuel_capacity': [data.get('Fuel_capacity', 15.0)],
            'Fuel_efficiency': [data.get('Fuel_efficiency', 25)]
        }

        # Model linear regression dari scikit-learn yang dilatih dengan Pandas
        # mengharapkan input berupa DataFrame dengan nama kolom yang persis sama
        df_features = pd.DataFrame(features)

        # Eksekusi prediksi (mengambil elemen pertama dari array hasil)
        prediction = model.predict(df_features)[0]

        # Mengembalikan hasil sebagai respons JSON
        return jsonify({
            'status': 'success',
            'data': {
                'predicted_price_in_thousands': round(prediction, 3)
            }
        }), 200

    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 400

if __name__ == '__main__':
    # Jalankan server Flask di port 5000
    application.run(debug=True, host='0.0.0.0', port=5000)