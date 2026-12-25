from flask import Flask, request, jsonify, send_file
import os
import io
import wave
import array
import asyncio
import edge_tts
import miniaudio
import speech_recognition as sr
from groq import Groq

app = Flask(__name__)
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

latest_audio = None

def boost_wav_volume(wav_bytes, gain=4.0):
    try:
        with wave.open(io.BytesIO(wav_bytes), 'rb') as wav_in:
            params = wav_in.getparams()
            frames = wav_in.readframes(wav_in.getnframes())
        
        samples = array.array('h', frames)
        for i in range(len(samples)):
            val = int(samples[i] * gain)
            samples[i] = max(-32768, min(32767, val))
            
        out_buf = io.BytesIO()
        with wave.open(out_buf, 'wb') as wav_out:
            wav_out.setparams(params)
            wav_out.writeframes(samples.tobytes())
        return out_buf.getvalue()
    except Exception as e:
        print("Boost error:", str(e))
        return wav_bytes

async def generate_wav_audio(text):
    communicate = edge_tts.Communicate(text, "en-US-ChristopherNeural")
    mp3_buffer = io.BytesIO()
    
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            mp3_buffer.write(chunk["data"])
            
    mp3_bytes = mp3_buffer.getvalue()
    
    decoded = miniaudio.decode(
        mp3_bytes,
        output_format=miniaudio.SampleFormat.SIGNED16,
        nchannels=1,
        sample_rate=16000
    )
    
    wav_buffer = io.BytesIO()
    with wave.open(wav_buffer, "wb") as wav_out:
        wav_out.setnchannels(1)
        wav_out.setsampwidth(2)
        wav_out.setframerate(16000)
        wav_out.writeframes(decoded.samples.tobytes())
        
    return wav_buffer.getvalue()

def speech_to_text(audio_bytes):
    # অডিওর ভলিউম ৪ গুণ বাড়ানো হচ্ছে যাতে ফ্রি Google STT-ও সহজেই কথা বুঝতে পারে
    boosted_audio = boost_wav_volume(audio_bytes, gain=2.0)
    
    # ১ম চেষ্টা: whisper-large-v3-turbo
    try:
        transcription = client.audio.transcriptions.create(
            file=("question.wav", boosted_audio, "audio/wav"),
            model="whisper-large-v3-turbo",
            language="en",
            response_format="json"
        )
        return transcription.text.strip()
    except Exception as err1:
        print("Turbo limit/error, trying whisper-large-v3:", str(err1))

    # ২য় চেষ্টা (ব্যাকআপ Groq মডেল): whisper-large-v3
    try:
        transcription = client.audio.transcriptions.create(
            file=("question.wav", boosted_audio, "audio/wav"),
            model="whisper-large-v3",
            language="en",
            response_format="json"
        )
        return transcription.text.strip()
    except Exception as err2:
        print("Groq STT limit/error, switching to Free Google STT:", str(err2))

    # ৩য় চেষ্টা (সর্বশেষ ব্যাকআপ): Free Google STT
    recognizer = sr.Recognizer()
   with sr.AudioFile(io.BytesIO(boosted_audio)) as source:
    recognizer.adjust_for_ambient_noise(source, duration=0.2)
    audio_data = recognizer.record(source)
    with sr.AudioFile(io.BytesIO(boosted_audio)) as source:
        audio_data = recognizer.record(source)
        try:
            return recognizer.recognize_google(audio_data, language="en-US").strip()
        except sr.UnknownValueError:
            return ""
        except Exception as g_err:
            print("Google STT error:", str(g_err))
            return ""

@app.route("/")
def home():
    return "ESP32 AI Voice Robot is Running!"

@app.route("/voice", methods=["POST"])
def voice():
    global latest_audio

    try:
        if "audio" not in request.files:
            return jsonify({"error": "Audio file missing"}), 400

        audio_bytes = request.files["audio"].read()

        question = speech_to_text(audio_bytes)
        print("Question:", question)

        if not question:
            return jsonify({"error": "No speech detected"}), 400

        # চ্যাট উত্তরের ক্ষেত্রেও ব্যাকআপ মডেল রাখা হয়েছে যাতে কোটা এরর না দেয়
        try:
            response = client.chat.completions.create(
                model="openai/gpt-oss-20b",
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
        except Exception:
            response = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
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
