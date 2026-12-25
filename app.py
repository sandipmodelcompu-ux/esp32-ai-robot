from flask import Flask, request, jsonify, send_file
import os
import io
import asyncio
import edge_tts
from pydub import AudioSegment
from groq import Groq

app = Flask(__name__)
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

latest_audio = None

async def generate_wav_audio(text):
    # Edge-TTS দিয়ে ন্যাচারাল ইংরেজি ভয়েস তৈরি করা হচ্ছে
    communicate = edge_tts.Communicate(text, "en-US-ChristopherNeural")
    mp3_buffer = io.BytesIO()
    
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            mp3_buffer.write(chunk["data"])
            
    mp3_buffer.seek(0)
    
    # MP3 অডিওকে ESP32-এর উপযোগী 16kHz, Mono, 16-bit WAV ফরম্যাটে রূপান্তর
    audio = AudioSegment.from_file(mp3_buffer, format="mp3")
    audio = audio.set_frame_rate(16000).set_channels(1).set_sample_width(2)
    
    wav_buffer = io.BytesIO()
    audio.export(wav_buffer, format="wav")
    return wav_buffer.getvalue()

@app.route("/")
def home():
    return "ESP32 AI Voice Robot is Running!"

@app.route("/voice", methods=["POST"])
def voice():
    global latest_audio

    try:
        if "audio" not in request.files:
            return jsonify({"error": "Audio file missing"}), 400

        audio_file = request.files["audio"]

        # 1. মাইক্রোফোনের অডিও টেক্সটে রূপান্তর
        transcription = client.audio.transcriptions.create(
            file=("question.wav", audio_file.read(), "audio/wav"),
            model="whisper-large-v3-turbo",
            language="en",
            response_format="json"
        )

        question = transcription.text.strip()
        print("Question:", question)

        if not question:
            return jsonify({"error": "No speech detected"}), 400

        # 2. AI-এর উত্তর তৈরি
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {
                    "role": "system",
                    "content": "You are a friendly robot. Reply in simple English in less than 180 characters."
                },
                {
                    "role": "user",
                    "content": question
                }
            ]
        )

        answer = response.choices[0].message.content.strip()[:200]
        print("AI Answer:", answer)

        # 3. উত্তরটিকে Edge-TTS দিয়ে WAV ভয়েসে রূপান্তর
        latest_audio = asyncio.run(generate_wav_audio(answer))

        return jsonify({
            "question": question,
            "answer": answer,
            "audio": "/audio"
        })

    except Exception as e:
        print("ERROR:", str(e))
        return jsonify({"error": str(e)}), 500

@app.route("/audio", methods=["GET"])
def audio():
    global latest_audio

    if latest_audio is None:
        return "No audio available", 404

    return send_file(
        io.BytesIO(latest_audio),
        mimetype="audio/wav",
        download_name="answer.wav"
    )

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)
