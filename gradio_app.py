
import gradio as gr
import pandas as pd
import joblib

# Load trained model and scaler
model = joblib.load("random_forest_model.pkl")
scaler = joblib.load("scaler.pkl")

# Prediction function
def predict(age, duration, campaign, pdays, previous):
    input_data = pd.DataFrame([{
        "age": age,
        "duration": duration,
        "campaign": campaign,
        "pdays": pdays,
        "previous": previous
    }])
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)[0]
    return "✅ Will Subscribe" if prediction == 1 else "❌ Will Not Subscribe"

# Define UI
app = gr.Interface(
    fn=predict,
    inputs=[
        gr.Number(label="Age"),
        gr.Number(label="Call Duration (seconds)"),
        gr.Number(label="Campaign Contacts"),
        gr.Number(label="Days Since Last Contact"),
        gr.Number(label="Previous Contacts")
    ],
    outputs="text",
    title="Bank Term Deposit Subscription Predictor",
    description="Enter client details to predict whether they will subscribe to a term deposit."
)

# Launch app with public link enabled
app.launch(share=True)
