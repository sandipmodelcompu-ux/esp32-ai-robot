from flask import Flask, request, jsonify
import os
from groq import Groq

app = Flask(__name__)

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

@app.route("/")
def home():
    return "ESP32 AI Robot Server is Running!"

@app.route("/test")
def test():
    return "TEST OK"

@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json()
    question = data.get("text", "")

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "user", "content": question}
        ]
    )

    answer = response.choices[0].message.content

    return jsonify({"answer": answer})
