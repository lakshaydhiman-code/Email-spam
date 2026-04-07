from flask import Flask, render_template, request
import pickle

app = Flask(__name__)
model = pickle.load(open("model/spam_model.pkl","rb"))
vectorizer = pickle.load(open("model/vectorizer.pkl","rb"))

@app.route("/",methods=["GET","POST"])
def home():
    prediction_text = ""

    if request.method == "POST":
        email = request.form.get("email")
        if email.strip() != "":
           email_vector = vectorizer.transform([email])
           prediction = model.predict(email_vector)
           if prediction[0] == 1:
               prediction_text = "Spam Email"
           else:
               prediction_text = "Not Spam"    
    
    return render_template("index.html",result=prediction_text)
if __name__ == "__main__":
    app.run(debug=True)