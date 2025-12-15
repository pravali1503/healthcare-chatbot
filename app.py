from flask import Flask, render_template, request, jsonify, session
from flask_session import Session
import os, re, random, pandas as pd, numpy as np, csv, warnings
from sklearn import preprocessing
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from difflib import get_close_matches

# ------------------ Setup ------------------
warnings.filterwarnings("ignore", category=DeprecationWarning)
app = Flask(__name__)
app.secret_key = "supersecret"
app.config["SESSION_TYPE"] = "filesystem"
Session(app)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ------------------ Load Data ------------------
def load_csv_safe(path):
    full_path = os.path.join(BASE_DIR, path)
    if os.path.exists(full_path):
        return pd.read_csv(full_path)
    else:
        raise FileNotFoundError(f"{full_path} not found!")

training = load_csv_safe('Data/Training.csv')
testing = load_csv_safe('Data/Testing.csv')

# Clean duplicated columns
training.columns = training.columns.str.replace(r"\.\d+$", "", regex=True)
testing.columns  = testing.columns.str.replace(r"\.\d+$", "", regex=True)
training = training.loc[:, ~training.columns.duplicated()]
testing  = testing.loc[:, ~testing.columns.duplicated()]

cols = training.columns[:-1]
x = training[cols]
y = training['prognosis']

# Encode target
le = preprocessing.LabelEncoder()
y = le.fit_transform(y)

# Train/test split
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.33, random_state=42)
model = RandomForestClassifier(n_estimators=300, random_state=42)
model.fit(x_train, y_train)

# ------------------ Load Dictionaries ------------------
severityDictionary, description_list, precautionDictionary = {}, {}, {}
symptoms_dict = {symptom: idx for idx, symptom in enumerate(cols)}

def load_description():
    path = os.path.join(BASE_DIR, 'MasterData/symptom_Description.csv')
    if os.path.exists(path):
        with open(path) as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) >= 2:
                    description_list[row[0]] = row[1]

def load_severity():
    path = os.path.join(BASE_DIR, 'MasterData/Symptom_severity.csv')
    if os.path.exists(path):
        with open(path) as f:
            reader = csv.reader(f)
            for row in reader:
                try:
                    severityDictionary[row[0]] = int(row[1])
                except: 
                    pass

def load_precautions():
    path = os.path.join(BASE_DIR, 'MasterData/symptom_precaution.csv')
    if os.path.exists(path):
        with open(path) as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) >= 5:
                    precautionDictionary[row[0]] = row[1:5]

load_description()
load_severity()
load_precautions()

# ------------------ Symptom Synonyms ------------------
symptom_synonyms = {
    "stomach ache":"stomach_pain","belly pain":"stomach_pain","tummy pain":"stomach_pain",
    "loose motion":"diarrhea","motions":"diarrhea","high temperature":"fever",
    "temperature":"fever","feaver":"fever","coughing":"cough","throat pain":"sore_throat",
    "cold":"chills","breathing issue":"breathlessness","shortness of breath":"breathlessness",
    "body ache":"muscle_pain"
}

def extract_symptoms(user_input, all_symptoms):
    extracted = []
    text = user_input.lower().replace("-", " ")
    
    # Match synonyms
    for phrase, mapped in symptom_synonyms.items():
        if phrase in text: extracted.append(mapped)
    
    # Match exact symptom names
    for symptom in all_symptoms:
        if symptom.replace("_"," ") in text: extracted.append(symptom)
    
    # Fuzzy matching
    words = re.findall(r"\w+", text)
    for word in words:
        close = get_close_matches(word, [s.replace("_"," ") for s in all_symptoms], n=1, cutoff=0.8)
        if close:
            for sym in all_symptoms:
                if sym.replace("_"," ") == close[0]:
                    extracted.append(sym)
    
    return list(set(extracted))

def predict_disease(symptoms_list):
    input_vector = np.zeros(len(symptoms_dict))
    for symptom in symptoms_list:
        if symptom in symptoms_dict:
            input_vector[symptoms_dict[symptom]] = 1
    pred_proba = model.predict_proba([input_vector])[0]
    pred_class = np.argmax(pred_proba)
    disease = le.inverse_transform([pred_class])[0]
    confidence = round(pred_proba[pred_class]*100,2)
    return disease, confidence, pred_proba

quotes = [
    "🌸 Health is wealth, take care of yourself.",
    "💪 A healthy outside starts from the inside.",
    "☀️ Every day is a chance to get stronger and healthier.",
    "🌿 Take a deep breath, your health matters the most.",
    "🌺 Remember, self-care is not selfish."
]

# ------------------ Flask Routes ------------------
@app.route('/')
def index():
    session.clear()
    session['step'] = 'welcome'
    return render_template('index.html')

@app.route('/chat', methods=['POST'])
def chat():
    data = request.get_json(force=True)
    user_msg = data.get('message', '').strip()
    step = session.get('step', 'welcome')

    # Step-based conversation
    if step == 'welcome':
        session['step'] = 'name'
        return jsonify(reply="🤖 Welcome to HealthCare ChatBot!\n👉 What is your name?")

    elif step == 'name':
        session['name'] = user_msg
        session['step'] = 'age'
        return jsonify(reply="👉 Please enter your age:")

    elif step == 'age':
        if not user_msg.isdigit():
            return jsonify(reply="❌ Age must be a number. Please enter your age:")
        session['age'] = int(user_msg)
        session['step'] = 'gender'
        return jsonify(reply="👉 What is your gender? (M/F/Other):")

    elif step == 'gender':
        session['gender'] = user_msg
        session['step'] = 'symptoms'
        return jsonify(reply="👉 Describe your symptoms in a sentence:")

    elif step == 'symptoms':
        symptoms_list = extract_symptoms(user_msg, cols)
        if not symptoms_list:
            return jsonify(reply="❌ Could not detect valid symptoms. Please describe again:")
        session['symptoms'] = symptoms_list
        disease, conf, _ = predict_disease(symptoms_list)
        session['pred_disease'] = disease
        session['step'] = 'days'
        return jsonify(reply=f"✅ Detected symptoms: {', '.join(symptoms_list)}\n👉 For how many days have you had these symptoms?")

    elif step == 'days':
        if not user_msg.isdigit():
            return jsonify(reply="❌ Please enter number of days (numeric):")
        session['days'] = int(user_msg)
        session['step'] = 'severity'
        return jsonify(reply="👉 On a scale of 1–10, how severe is your condition?")

    elif step == 'severity':
        if not user_msg.isdigit() or not (1 <= int(user_msg) <= 10):
            return jsonify(reply="❌ Severity must be a number between 1 and 10:")
        session['severity'] = int(user_msg)
        session['step'] = 'preexist'
        return jsonify(reply="👉 Do you have any pre-existing conditions?")

    elif step == 'preexist':
        session['preexist'] = user_msg
        session['step'] = 'lifestyle'
        return jsonify(reply="👉 Do you smoke, drink alcohol, or have irregular sleep?")

    elif step == 'lifestyle':
        session['lifestyle'] = user_msg
        session['step'] = 'family'
        return jsonify(reply="👉 Any family history of similar illness?")

    elif step == 'family':
        session['family'] = user_msg
        # disease-specific guided symptoms
        disease = session['pred_disease']
        df = training[training['prognosis'] == disease]
        if not df.empty:
            disease_symptoms = list(df.iloc[0][:-1][df.iloc[0][:-1] == 1].index)
        else:
            disease_symptoms = []
        session['disease_syms'] = disease_symptoms
        session['ask_index'] = 0
        session['step'] = 'guided'
        return ask_next_symptom()

    elif step == 'guided':
        idx = session['ask_index'] - 1
        msg = user_msg.lower()
        if msg not in ['yes', 'no']:
            return jsonify(reply="❌ Please answer with 'yes' or 'no'.")
        if idx >= 0 and idx < len(session['disease_syms']):
            if msg == 'yes':
                session['symptoms'].append(session['disease_syms'][idx])
        return ask_next_symptom()

    elif step == 'final':
        return final_prediction()

# ------------------ Helper Functions ------------------
def ask_next_symptom():
    i = session['ask_index']
    ds = session.get('disease_syms', [])
    if i < min(8, len(ds)):
        sym = ds[i]
        session['ask_index'] += 1
        return jsonify(reply=f"👉 Do you also have {sym.replace('_',' ')}? (yes/no):")
    else:
        session['step'] = 'final'
        return final_prediction()

def final_prediction():
    disease, conf, _ = predict_disease(session.get('symptoms', []))
    about = description_list.get(disease, 'No description available.')
    precautions = precautionDictionary.get(disease, [])
    
    text = (f"🩺 Based on your answers, you may have **{disease}**\n"
            f"🔎 Confidence: {conf}%\n📖 About: {about}\n")
    
    if precautions:
        text += "\n🛡️ Suggested precautions:\n" + "\n".join(f"{i+1}. {p}" for i,p in enumerate(precautions))
    
    text += "\n💡 " + random.choice(quotes)
    text += f"\n\nThank you for using the chatbot, {session.get('name', 'User')}! Stay healthy."
    
    return jsonify(reply=text)

# ------------------ Run App ------------------
if __name__ == "__main__":
    app.run(debug=True)
