from flask import Flask, request, jsonify, send_file
import os
import io
import wave
import audioop
from groq import Groq

app = Flask(__name__)
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

latest_audio = None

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

        # 1. Convert microphone audio to text
        transcription = client.audio.transcriptions.create(
            file=("question.wav", audio_file.read(), "audio/wav"),
            model="whisper-large-v3",
            language="en",
            response_format="json"
        )

        question = transcription.text.strip()
        print("Question:", question)

        if not question:
            return jsonify({"error": "No speech detected"}), 400

        # 2. Ask AI
        response = client.chat.completions.create(
            model="openai/gpt-oss-120b",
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

        # 3. Convert answer to speech
        speech = client.audio.speech.create(
            model="canopylabs/orpheus-v1-english",
            voice="troy",
            input=answer,
            response_format="wav"
        )

        raw_wav = speech.read()

        # ESP32-এর RAM বাঁচাতে অডিও 16kHz Mono করা হচ্ছে (সাইজ ~৭২০ KB থেকে কমে ~৬০ KB হবে)
        with wave.open(io.BytesIO(raw_wav), 'rb') as wav_in:
            params = wav_in.getparams()
            frames = wav_in.readframes(params.nframes)
            if params.nchannels == 2:
                frames = audioop.tomono(frames, params.sampwidth, 0.5, 0.5)
            converted_frames, _ = audioop.ratecv(frames, params.sampwidth, 1, params.framerate, 16000, None)

            out_buf = io.BytesIO()
            with wave.open(out_buf, 'wb') as wav_out:
                wav_out.setnchannels(1)
                wav_out.setsampwidth(params.sampwidth)
                wav_out.setframerate(16000)
                wav_out.writeframes(converted_frames)

            latest_audio = out_buf.getvalue()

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
